# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check Triton MLU catalog scoring against full-window FP32 normalization."""

import pytest
import torch

from vllm_gr.constraints.scoring import score_unscaled_selected_tokens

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
