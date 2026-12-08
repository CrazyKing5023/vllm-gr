# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check the MLU all-layer KV reorder against request-local indexing."""

import pytest
import torch


@pytest.mark.l2
@pytest.mark.mlu_test
@torch.inference_mode()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_select_unshared_kv_fused_matches_reference(dtype):
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("no MLU device is visible")
    pytest.importorskip("triton")
    from triton.backends import backends

    if "mlu" not in backends:
        pytest.skip("requires the MLU Triton backend")

    from vllm_gr.ops.mlu.beam_kv_reorder import select_unshared_kv_fused

    batch, width, layers, heads, dim = 2, 11, 2, 8, 128
    rows = batch * width
    shape = (layers, 2, rows, 2, heads, dim)
    original = torch.arange(layers * 2 * rows * 2 * heads * dim, dtype=torch.int32)
    original = original.reshape(shape).to(torch.int16)
    device = torch.device("mlu")
    pool = original.to(device).view(dtype)
    scratch = torch.empty((layers, 2, rows, heads, dim), dtype=dtype, device=device)
    parents = torch.tensor(
        [10, 0, 10, 1, 0, 2, 6, 3, 5, 4, 11, 2, 9, 0, 9, 1, 5, 6, 3, 10, 4, -1],
        dtype=torch.int32,
    )
    active = torch.ones(rows, dtype=torch.bool)
    active[4] = False
    active[13] = False
    expected_parents = torch.where(active & (parents >= 0) & (parents < width), parents, 0)
    request_offsets = torch.arange(batch).repeat_interleave(width) * width
    expected = original.clone()
    expected[:, :, :, 0] = original[:, :, :, 0].index_select(2, request_offsets + expected_parents)

    assert select_unshared_kv_fused(parents.to(device), active.to(device), pool, scratch, width)
    torch.testing.assert_close(pool.view(torch.int16).cpu(), expected, atol=0, rtol=0)
