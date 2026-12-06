# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Fuse MLU's one/two-token attention with a TMO prefix state."""

import torch
import triton
import triton.language as tl


@triton.jit
def _merge_mlu_short_suffix(
    Q,
    K,
    V,
    Prefix,
    PrefixLSE,
    ParentK,
    ParentV,
    ParentIds,
    Active,
    Out,
    Q_STRIDES: tl.constexpr,
    K_STRIDES: tl.constexpr,
    V_STRIDES: tl.constexpr,
    PREFIX_STRIDES: tl.constexpr,
    LSE_STRIDES: tl.constexpr,
    CACHE_STRIDES: tl.constexpr,
    OUT_STRIDES: tl.constexpr,
    ACTIVE_STRIDE: tl.constexpr,
    PARENT_STRIDE: tl.constexpr,
    BEAM_WIDTH: tl.constexpr,
    SCALE: tl.constexpr,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DIM: tl.constexpr,
    DEPTH: tl.constexpr,
    TILE: tl.constexpr,
):
    work = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row, q_head = work // HEADS, work % HEADS
    kv_head = q_head // GROUP_SIZE
    dim = tl.arange(0, DIM)
    valid = row < ROWS
    live = valid & tl.load(Active + row * ACTIVE_STRIDE, valid, other=False)

    q_offset = row[:, None] * Q_STRIDES[0] + q_head[:, None] * Q_STRIDES[1]
    k_offset = row[:, None] * K_STRIDES[0] + kv_head[:, None] * K_STRIDES[1]
    v_offset = row[:, None] * V_STRIDES[0] + kv_head[:, None] * V_STRIDES[1]
    q = tl.load(Q + q_offset + dim[None, :] * Q_STRIDES[2], live[:, None], other=0).to(tl.float32)
    # Retain the step-one KV once per GQA group. Each head reads its own Q.
    key = tl.load(K + k_offset + dim[None, :] * K_STRIDES[2], valid[:, None], other=0)
    value = tl.load(V + v_offset + dim[None, :] * V_STRIDES[2], valid[:, None], other=0)

    prefix_offset = row[:, None] * PREFIX_STRIDES[0] + q_head[:, None] * PREFIX_STRIDES[1]
    prefix = tl.load(
        Prefix + prefix_offset + dim[None, :] * PREFIX_STRIDES[2], live[:, None], other=0
    ).to(tl.float32)
    prefix_lse = tl.load(
        PrefixLSE + row * LSE_STRIDES[0] + q_head * LSE_STRIDES[1], live, other=-float("inf")
    )
    score = tl.sum(q * key.to(tl.float32), axis=1) * SCALE
    peak = tl.maximum(prefix_lse, score)
    cache_offset = (
        row[:, None] * CACHE_STRIDES[0]
        + kv_head[:, None] * CACHE_STRIDES[2]
        + dim[None, :] * CACHE_STRIDES[3]
    )

    if DEPTH == 1:
        store = (valid & (q_head % GROUP_SIZE == 0))[:, None]
        tl.store(ParentK + cache_offset, key, store)
        tl.store(ParentV + cache_offset, value, store)
    else:
        if BEAM_WIDTH:
            parent = tl.load(ParentIds + row * PARENT_STRIDE, live, other=0)
            live = live & (parent >= 0) & (parent < BEAM_WIDTH)
            parent_row = row // BEAM_WIDTH * BEAM_WIDTH + tl.where(live, parent, 0)
            cache_offset += (parent_row - row)[:, None] * CACHE_STRIDES[0]
        prev_key = tl.load(ParentK + cache_offset, live[:, None], other=0).to(tl.float32)
        prev_value = tl.load(ParentV + cache_offset, live[:, None], other=0).to(tl.float32)
        prev_score = tl.sum(q * prev_key, axis=1) * SCALE
        peak = tl.maximum(peak, prev_score)

    prefix_mass = tl.exp(prefix_lse - peak)
    current_mass = tl.exp(score - peak)
    numerator = prefix * prefix_mass[:, None] + value.to(tl.float32) * current_mass[:, None]
    denominator = prefix_mass + current_mass
    if DEPTH == 2:
        prev_mass = tl.exp(prev_score - peak)
        numerator += prev_value * prev_mass[:, None]
        denominator += prev_mass

    result = tl.where(live[:, None], numerator / denominator[:, None], 0.0)
    out_offset = row[:, None] * OUT_STRIDES[0] + q_head[:, None] * OUT_STRIDES[1]
    tl.store(Out + out_offset + dim[None, :] * OUT_STRIDES[2], result, valid[:, None])


@triton.jit
def _merge_mlu_short_suffix_gqa2(
    Q,
    K,
    V,
    Prefix,
    PrefixLSE,
    ParentK,
    ParentV,
    ParentIds,
    Active,
    Out,
    Q_STRIDES: tl.constexpr,
    K_STRIDES: tl.constexpr,
    V_STRIDES: tl.constexpr,
    PREFIX_STRIDES: tl.constexpr,
    LSE_STRIDES: tl.constexpr,
    CACHE_STRIDES: tl.constexpr,
    OUT_STRIDES: tl.constexpr,
    ACTIVE_STRIDE: tl.constexpr,
    PARENT_STRIDE: tl.constexpr,
    BEAM_WIDTH: tl.constexpr,
    SCALE: tl.constexpr,
    ROWS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
):
    work = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row, kv_head = work // KV_HEADS, work % KV_HEADS
    dim = tl.arange(0, DIM)
    valid = row < ROWS
    live = valid & tl.load(Active + row * ACTIVE_STRIDE, valid, other=False)
    parent = tl.load(ParentIds + row * PARENT_STRIDE, live, other=0)
    live = live & (parent >= 0) & (parent < BEAM_WIDTH)
    parent_row = row // BEAM_WIDTH * BEAM_WIDTH + tl.where(live, parent, 0)

    k_offset = row[:, None] * K_STRIDES[0] + kv_head[:, None] * K_STRIDES[1]
    v_offset = row[:, None] * V_STRIDES[0] + kv_head[:, None] * V_STRIDES[1]
    parent_offset = (
        parent_row[:, None] * CACHE_STRIDES[0]
        + kv_head[:, None] * CACHE_STRIDES[2]
        + dim[None, :] * CACHE_STRIDES[3]
    )
    # The two Query heads share both private KV tokens. Load them once per
    # group, keeping each Query's separate prefix state and softmax.
    key = tl.load(K + k_offset + dim[None, :] * K_STRIDES[2], live[:, None], other=0)
    value = tl.load(V + v_offset + dim[None, :] * V_STRIDES[2], live[:, None], other=0)
    prev_key = tl.load(ParentK + parent_offset, live[:, None], other=0)
    prev_value = tl.load(ParentV + parent_offset, live[:, None], other=0)
    for lane in tl.range(0, 2, loop_unroll_factor=1):
        q_head = 2 * kv_head + lane
        q_offset = row[:, None] * Q_STRIDES[0] + q_head[:, None] * Q_STRIDES[1]
        prefix_offset = row[:, None] * PREFIX_STRIDES[0] + q_head[:, None] * PREFIX_STRIDES[1]
        q = tl.load(Q + q_offset + dim[None, :] * Q_STRIDES[2], live[:, None], other=0).to(
            tl.float32
        )
        prefix = tl.load(
            Prefix + prefix_offset + dim[None, :] * PREFIX_STRIDES[2], live[:, None], other=0
        ).to(tl.float32)
        prefix_lse = tl.load(
            PrefixLSE + row * LSE_STRIDES[0] + q_head * LSE_STRIDES[1], live, other=-float("inf")
        )
        score = tl.sum(q * key.to(tl.float32), axis=1) * SCALE
        prev_score = tl.sum(q * prev_key.to(tl.float32), axis=1) * SCALE
        peak = tl.maximum(tl.maximum(prefix_lse, score), prev_score)
        prefix_mass = tl.exp(prefix_lse - peak)
        current_mass = tl.exp(score - peak)
        prev_mass = tl.exp(prev_score - peak)
        numerator = prefix * prefix_mass[:, None] + value.to(tl.float32) * current_mass[:, None]
        numerator += prev_value.to(tl.float32) * prev_mass[:, None]
        denominator = prefix_mass + current_mass + prev_mass
        result = tl.where(live[:, None], numerator / denominator[:, None], 0.0)
        out_offset = row[:, None] * OUT_STRIDES[0] + q_head[:, None] * OUT_STRIDES[1]
        tl.store(Out + out_offset + dim[None, :] * OUT_STRIDES[2], result, valid[:, None])


def merge_mlu_short_suffix(
    output: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    prefix: torch.Tensor,
    prefix_lse: torch.Tensor,
    parent_key: torch.Tensor,
    parent_value: torch.Tensor,
    active_rows: torch.Tensor,
    scale: float,
    depth: int,
    *,
    parent_ids: torch.Tensor | None = None,
    beam_width: int = 0,
) -> None:
    """Merge a natural-log FP32 prefix state with one or two private tokens.

    Step one saves its token. Step two reads the selected parent's saved token.
    At the last step the current K/V is consumed directly from the projection.
    Output may alias the prefix result; every program owns distinct output rows.
    """
    rows, heads, dim = query.shape
    kv_heads = key.shape[1]
    if (
        depth == 2
        and parent_ids is not None
        and beam_width == 128
        and rows >= 512
        and dim == 128
        and heads == 2 * kv_heads
    ):
        gqa_tile = 64
        _merge_mlu_short_suffix_gqa2[(triton.cdiv(rows * kv_heads, gqa_tile),)](
            query,
            key,
            value,
            prefix,
            prefix_lse,
            parent_key,
            parent_value,
            parent_ids,
            active_rows,
            output,
            query.stride(),
            key.stride(),
            value.stride(),
            prefix.stride(),
            prefix_lse.stride(),
            parent_key.stride(),
            output.stride(),
            active_rows.stride(0),
            parent_ids.stride(0),
            beam_width,
            scale,
            rows,
            kv_heads,
            dim,
            gqa_tile,
            num_warps=1,
            num_stages=1,
        )
        return

    tile = 256 if depth == 1 and rows >= 512 else 128
    _merge_mlu_short_suffix[(triton.cdiv(rows * heads, tile),)](
        query,
        key,
        value,
        prefix,
        prefix_lse,
        parent_key,
        parent_value,
        parent_ids,
        active_rows,
        output,
        query.stride(),
        key.stride(),
        value.stride(),
        prefix.stride(),
        prefix_lse.stride(),
        parent_key.stride(),
        output.stride(),
        active_rows.stride(0),
        parent_ids.stride(0) if parent_ids is not None else 0,
        beam_width if parent_ids is not None else 0,
        scale,
        rows,
        heads,
        heads // kv_heads,
        dim,
        depth,
        tile,
        num_warps=1,
        num_stages=1,
    )
