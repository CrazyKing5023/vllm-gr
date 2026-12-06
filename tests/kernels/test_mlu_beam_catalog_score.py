# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check Triton MLU catalog scoring against full-window FP32 normalization."""

import pytest
import torch

from vllm_gr.constraints.scoring import score_selected_tokens, score_unscaled_selected_tokens

pytestmark = [pytest.mark.mlu_test, pytest.mark.l2]


@pytest.fixture
def mlu_device() -> torch.device:
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("no MLU device is visible")
    return torch.device("mlu", torch.mlu.current_device())


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
@torch.inference_mode()
def test_single_child_uses_full_vocabulary_and_reports_poison(
    mlu_device: torch.device, dtype: torch.dtype
) -> None:
    from vllm_gr.ops.mlu.beam_catalog_score import score_single_child_mlu

    vocab_size = 8195
    logits = ((torch.arange(vocab_size) % 97).float() / 16 - 6).repeat(9, 1).to(dtype)
    token_ids = torch.tensor([[0], [0], [8194], [0], [0], [0], [0], [0], [0]], dtype=torch.int32)
    valid = torch.ones_like(token_ids, dtype=torch.bool)
    # Rows 0 and 1 have exactly tied scores. The last vocabulary token is
    # outside their legal set but must enter their normalization denominator.
    logits[:2, -1] = 10
    logits[2, -1] = 3.125
    logits[3, 4096] = float("nan")
    logits[4, 6144] = float("inf")
    logits[5, 0] = float("-inf")
    logits[6].fill_(float("-inf"))
    valid[7:] = False
    logits[8, -1] = float("inf")

    expected, expected_invalid = score_unscaled_selected_tokens(logits, token_ids, valid)
    result = score_single_child_mlu(
        logits.to(mlu_device), token_ids.to(mlu_device), valid.to(mlu_device)
    )
    assert result is not None, "expected the Triton kernel to accept contiguous MLU inputs"
    logprobs, invalid_rows = result
    assert logprobs.device == invalid_rows.device == mlu_device
    assert logprobs.shape == (9, 1) and invalid_rows.shape == (9,)
    assert logprobs.dtype == torch.float32 and invalid_rows.dtype == torch.bool

    actual = logprobs.cpu()
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=0.0, equal_nan=True)
    torch.testing.assert_close(invalid_rows.cpu(), expected_invalid)
    assert not invalid_rows.cpu()[5:8].any()
    assert invalid_rows.cpu()[8]
    assert actual[0, 0].item() == actual[1, 0].item()
    cumulative = actual[:3, 0] + torch.tensor([-0.25, -0.25, -0.5])
    assert cumulative.argsort(descending=True, stable=True).tolist() == [2, 0, 1]


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
@pytest.mark.parametrize("per_row", (False, True))
@torch.inference_mode()
def test_multi_child_scaled_scores_keep_order_and_original_poison_flags(
    mlu_device: torch.device, dtype: torch.dtype, per_row: bool
) -> None:
    from vllm_gr.ops.mlu.beam_catalog_score import score_selected_tokens_mlu

    rows, vocab = 9, 8201
    logits = ((torch.arange(vocab) % 97).float() / 16 - 6).repeat(rows, 1).to(dtype)
    ids = torch.tensor([16, 0, vocab - 1, 17, vocab - 2], dtype=torch.int32).repeat(rows, 1)
    valid = torch.ones_like(ids, dtype=torch.bool)
    # Keep stable caller ordering for a tie, even with other legal candidates.
    logits[:, 16] = logits[:, 0]
    logits[0, 4099] = 10
    logits[1, 4099] = float("nan")
    logits[2, 4100] = float("inf")
    logits[3].fill_(float("-inf"))
    logits[4, 0] = float("-inf")
    valid[5] = False
    valid[6] = False
    logits[6, 6144] = float("nan")
    ids[7, -1] = vocab
    valid[8] = False
    logits[8, 6150] = 100
    temperatures = (
        torch.tensor([0.0, 1.0, 0.6, 2.0, 0.6, 1.0, 0.0, 0.5, 1.0e-37])
        if per_row
        else torch.tensor([0.6])
    )

    expected = score_selected_tokens(logits, ids, valid, temperatures)
    expected_poison = (logits.isnan() | logits.isposinf()).any(dim=1)
    device_ids = ids.to(mlu_device)
    result = score_selected_tokens_mlu(
        logits.to(mlu_device), device_ids, valid.to(mlu_device), temperatures.to(mlu_device)
    )
    assert result is not None, "expected a supported MLU Catalog score launch"
    scores, invalid_rows = result
    torch.testing.assert_close(device_ids.cpu(), ids)
    torch.testing.assert_close(scores.cpu(), expected, atol=2e-5, rtol=0.0, equal_nan=True)
    torch.testing.assert_close(invalid_rows.cpu(), expected_poison)
    assert scores[0, 0].item() == scores[0, 1].item()
    assert invalid_rows[6].item()
    assert not invalid_rows[8].item()


@pytest.mark.parametrize("single_child", (False, True))
@torch.inference_mode()
def test_strided_catalog_window_uses_global_ids_and_masks_outside_poison(
    mlu_device: torch.device, single_child: bool
) -> None:
    from vllm_gr.ops.mlu.beam_catalog_score import (
        score_selected_tokens_mlu,
        score_single_child_mlu,
    )

    rows, vocab, offset, width = 9, 8201, 1, 8195
    full = ((torch.arange(vocab) % 97).float() / 16 - 6).repeat(rows, 1).bfloat16()
    full[0, 0] = float("nan")
    full[1, -1] = float("inf")
    full[2, 4099] = float("inf")
    full[3, 4099] = float("nan")
    full[4, 1:8196] = float("-inf")
    full[8, -1] = 100
    token_ids = torch.tensor([offset, offset + width - 1, 0], dtype=torch.int32).repeat(rows, 1)
    valid = token_ids != 0
    valid[3] = False
    temps = torch.tensor([0.0, 1.0, 2.0, 0.6, 1.0, 0.5, 0.6, 2.0, 1.0])
    window = full.narrow(1, offset, width)
    device_window = full.to(mlu_device).narrow(1, offset, width)
    assert not device_window.is_contiguous()
    assert device_window.stride() == (vocab, 1) and device_window.storage_offset() == offset

    if single_child:
        token_ids = token_ids[:, :1].contiguous()
        valid = valid[:, :1].contiguous()
        expected, expected_invalid = score_unscaled_selected_tokens(
            window, token_ids, valid, vocab_offset=offset
        )
        actual = score_single_child_mlu(
            device_window, token_ids.to(mlu_device), valid.to(mlu_device), vocab_offset=offset
        )
    else:
        expected = score_selected_tokens(window, token_ids, valid, temps, vocab_offset=offset)
        expected_invalid = (window.isnan() | window.isposinf()).any(dim=1)
        actual = score_selected_tokens_mlu(
            device_window, token_ids.to(mlu_device), valid.to(mlu_device), temps.to(mlu_device),
            vocab_offset=offset,
        )
    assert actual is not None, "expected a strided native MLU Catalog score launch"
    scores, invalid = actual
    torch.testing.assert_close(scores.cpu(), expected, atol=2e-5, rtol=0.0, equal_nan=True)
    torch.testing.assert_close(invalid.cpu(), expected_invalid)
    assert invalid.tolist() == [False, False, True, True, False, False, False, False, False]
