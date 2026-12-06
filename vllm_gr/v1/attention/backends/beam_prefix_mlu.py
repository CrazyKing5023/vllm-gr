# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Merge two equally shaped groups of MLU paged Prompt Attention states."""

import torch
import triton
import triton.language as tl


@triton.jit
def _merge_prefix_pair(
    Partial,
    LSE,
    Out,
    OutLSE,
    PARTIAL_STRIDES: tl.constexpr,
    LSE_STRIDES: tl.constexpr,
    OUT_STRIDES: tl.constexpr,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
):
    work = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row, head = work // HEADS, work % HEADS
    dim = tl.arange(0, DIM)
    valid = row < ROWS
    lse_offset = row * LSE_STRIDES[0] + head * LSE_STRIDES[1]
    lse0 = tl.load(LSE + lse_offset, valid, other=0)
    lse1 = tl.load(LSE + lse_offset + ROWS * LSE_STRIDES[0], valid, other=0)
    maximum = tl.maximum(lse0, lse1)
    mass0 = tl.exp(lse0 - maximum)
    mass1 = tl.exp(lse1 - maximum)
    normalizer = mass0 + mass1

    offset = (
        row[:, None] * PARTIAL_STRIDES[0]
        + head[:, None] * PARTIAL_STRIDES[1]
        + dim[None, :] * PARTIAL_STRIDES[2]
    )
    part0 = tl.load(Partial + offset, valid[:, None], other=0).to(tl.float32)
    part1 = tl.load(Partial + offset + ROWS * PARTIAL_STRIDES[0], valid[:, None], other=0).to(
        tl.float32
    )
    merged = (part0 * mass0[:, None] + part1 * mass1[:, None]) / normalizer[:, None]
    out_offset = (
        row[:, None] * OUT_STRIDES[0]
        + head[:, None] * OUT_STRIDES[1]
        + dim[None, :] * OUT_STRIDES[2]
    )
    tl.store(Out + out_offset, merged, valid[:, None])
    tl.store(OutLSE + work, maximum + tl.log(normalizer), valid)


def merge_mlu_prefix_pair(
    output: torch.Tensor, partial: torch.Tensor, partial_lse: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge segment-major states for two nonempty, page-aligned Prompt spans."""
    rows, heads, dim = output.shape
    lse = torch.empty((rows, heads, 1), dtype=torch.float32, device=output.device)
    tile = 64
    _merge_prefix_pair[(triton.cdiv(rows * heads, tile),)](
        partial,
        partial_lse,
        output,
        lse,
        partial.stride(),
        partial_lse.stride(),
        output.stride(),
        rows,
        heads,
        dim,
        tile,
        num_warps=1,
        num_stages=1,
    )
    return output, lse
