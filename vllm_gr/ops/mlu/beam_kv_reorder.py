# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Duplicate-safe, bit-exact all-layer MLU KV gather/scatter primitives."""

import torch
import triton
import triton.language as tl

# mypy: disable-error-code="misc,no-untyped-def"


@triton.jit
def _select_kv_gather_kernel(
    pool,
    scratch,
    beam_index,
    active_rows,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_BLOCKS: tl.constexpr,
    POOL_ROW_STRIDE: tl.constexpr,
    FEATURES: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
):
    program = tl.program_id(0)
    plane = program // ROW_BLOCKS
    row = (program % ROW_BLOCKS) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    feature = tl.arange(0, BLOCK_FEATURES)
    valid = row < ROWS
    parent = tl.load(beam_index + row, valid, other=0)
    active = tl.load(active_rows + row, valid, other=False)
    parent = tl.where(active & (parent >= 0) & (parent < WIDTH), parent, 0)
    source_row = row // WIDTH * WIDTH + parent
    source = (plane * ROWS + source_row[:, None]) * POOL_ROW_STRIDE + feature[None, :]
    target = (plane * ROWS + row[:, None]) * FEATURES + feature[None, :]
    mask = valid[:, None] & (feature[None, :] < FEATURES)
    tl.store(scratch + target, tl.load(pool + source, mask), mask)


@triton.jit
def _select_kv_scatter_kernel(
    pool,
    scratch,
    ROWS: tl.constexpr,
    ROW_BLOCKS: tl.constexpr,
    POOL_ROW_STRIDE: tl.constexpr,
    FEATURES: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
):
    program = tl.program_id(0)
    plane = program // ROW_BLOCKS
    row = (program % ROW_BLOCKS) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    feature = tl.arange(0, BLOCK_FEATURES)
    slot = plane * ROWS + row[:, None]
    source = slot * FEATURES + feature[None, :]
    target = slot * POOL_ROW_STRIDE + feature[None, :]
    mask = (row[:, None] < ROWS) & (feature[None, :] < FEATURES)
    tl.store(pool + target, tl.load(scratch + source, mask), mask)


def select_unshared_kv_fused(
    beam_index: torch.Tensor,
    active_rows: torch.Tensor,
    unshared_kv: torch.Tensor,
    aux_kv: torch.Tensor,
    beam_width: int,
) -> bool:
    """Reorder the first private token of each child through all-layer scratch.

    The pool is [layer, K/V, row, token, KV head, dim]. Scratch holds its first
    token in child order. Both tensors come from separate worker allocations.
    The launches run on the current stream and keep the pool address stable.
    Return False for layouts that need the Torch reference path.
    """
    if (
        beam_width <= 0
        or unshared_kv.device.type != "mlu"
        or unshared_kv.ndim != 6
        or unshared_kv.dtype not in (torch.bfloat16, torch.float16)
        or not unshared_kv.is_contiguous()
    ):
        return False

    layers, planes, rows, tokens, heads, dim = unshared_kv.shape
    features = heads * dim
    if (
        planes != 2
        or layers == 0
        or rows == 0
        or rows % beam_width
        or tokens == 0
        or not 0 < features <= 2048
        or unshared_kv.numel() >= 2**31
        or aux_kv.shape != (layers, planes, rows, heads, dim)
        or aux_kv.dtype != unshared_kv.dtype
        or aux_kv.device != unshared_kv.device
        or not aux_kv.is_contiguous()
        or beam_index.shape != (rows,)
        or beam_index.dtype != torch.int32
        or beam_index.device != unshared_kv.device
        or not beam_index.is_contiguous()
        or active_rows.shape != (rows,)
        or active_rows.dtype != torch.bool
        or active_rows.device != unshared_kv.device
        or not active_rows.is_contiguous()
    ):
        return False

    # Use typed, same-size integer views so the copies preserve all KV bits.
    pool = unshared_kv.view(torch.int16)
    scratch = aux_kv.view(torch.int16)
    block_rows = 8
    row_blocks = triton.cdiv(rows, block_rows)
    grid = (layers * planes * row_blocks,)
    layout = {
        "ROWS": rows,
        "ROW_BLOCKS": row_blocks,
        "POOL_ROW_STRIDE": tokens * features,
        "FEATURES": features,
        "BLOCK_ROWS": block_rows,
        "BLOCK_FEATURES": triton.next_power_of_2(features),
        "num_warps": 1,
        "num_stages": 1,
    }
    _select_kv_gather_kernel[grid](
        pool, scratch, beam_index, active_rows, WIDTH=beam_width, **layout
    )
    _select_kv_scatter_kernel[grid](pool, scratch, **layout)
    return True
