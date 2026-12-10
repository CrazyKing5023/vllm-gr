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
    SCALE: tl.constexpr,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DIM: tl.constexpr,
    DEPTH: tl.constexpr,
    BEAM_WIDTH: tl.constexpr,
    SUFFIX_WIDTH: tl.constexpr,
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
    cache_row = row
    if BEAM_WIDTH != SUFFIX_WIDTH:
        cache_row = row // BEAM_WIDTH * SUFFIX_WIDTH + row % BEAM_WIDTH
    cache_offset = (
        cache_row[:, None] * CACHE_STRIDES[0]
        + kv_head[:, None] * CACHE_STRIDES[2]
        + dim[None, :] * CACHE_STRIDES[3]
    )

    if DEPTH == 1:
        store = (valid & (q_head % GROUP_SIZE == 0))[:, None]
        tl.store(ParentK + cache_offset, key, store)
        tl.store(ParentV + cache_offset, value, store)
    else:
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
    SCALE: tl.constexpr,
    ROWS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
    FULL_TILE: tl.constexpr,
):
    work = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row, kv_head = work // KV_HEADS, work % KV_HEADS
    dim = tl.arange(0, DIM)
    if FULL_TILE:
        # Every row in a full tile has allocated input and reordered KV.
        live = tl.load(Active + row * ACTIVE_STRIDE)
        input_mask = None
        input_other = None
        lse_mask = None
        lse_other = None
        store_mask = None
    else:
        valid = row < ROWS
        live = valid & tl.load(Active + row * ACTIVE_STRIDE, valid, other=False)
        input_other = 0
        lse_other = -float("inf")
        store_mask = valid[:, None]
        input_mask = live[:, None]
        lse_mask = live

    k_offset = row[:, None] * K_STRIDES[0] + kv_head[:, None] * K_STRIDES[1]
    v_offset = row[:, None] * V_STRIDES[0] + kv_head[:, None] * V_STRIDES[1]
    parent_offset = (
        row[:, None] * CACHE_STRIDES[0]
        + kv_head[:, None] * CACHE_STRIDES[2]
        + dim[None, :] * CACHE_STRIDES[3]
    )
    # The two Query heads share both private KV tokens. Load them once per
    # group, keeping each Query's separate prefix state and softmax.
    key = tl.load(K + k_offset + dim[None, :] * K_STRIDES[2], input_mask, other=input_other)
    value = tl.load(V + v_offset + dim[None, :] * V_STRIDES[2], input_mask, other=input_other)
    prev_key = tl.load(ParentK + parent_offset, input_mask, other=input_other)
    prev_value = tl.load(ParentV + parent_offset, input_mask, other=input_other)
    for lane in tl.range(0, 2, loop_unroll_factor=1):
        q_head = 2 * kv_head + lane
        q_offset = row[:, None] * Q_STRIDES[0] + q_head[:, None] * Q_STRIDES[1]
        prefix_offset = row[:, None] * PREFIX_STRIDES[0] + q_head[:, None] * PREFIX_STRIDES[1]
        q = tl.load(Q + q_offset + dim[None, :] * Q_STRIDES[2], input_mask, other=input_other).to(
            tl.float32
        )
        prefix = tl.load(
            Prefix + prefix_offset + dim[None, :] * PREFIX_STRIDES[2], input_mask, other=input_other
        ).to(tl.float32)
        prefix_lse = tl.load(
            PrefixLSE + row * LSE_STRIDES[0] + q_head * LSE_STRIDES[1], lse_mask, other=lse_other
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
        tl.store(Out + out_offset + dim[None, :] * OUT_STRIDES[2], result, store_mask)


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
    beam_width: int = 0,
    suffix_width: int | None = None,
) -> None:
    """Merge a natural-log FP32 prefix state with one or two private tokens.

    Step one saves its token. Step two reads reordered history in child order.
    At the last step the current K/V is consumed directly from the projection.
    Output may alias the prefix result; every program owns distinct output rows.
    A compact first step writes into each request's original private KV slots.
    """
    rows, heads, dim = query.shape
    kv_heads = key.shape[1]
    # Reuse the full-tile D2 path only when all rows and both private KV
    # tokens are backed by the expected request-major physical geometry.
    wide_aligned = (
        depth == 2
        and beam_width in (256, 512)
        and rows in (beam_width, 4 * beam_width, 8 * beam_width)
        and (heads, kv_heads, dim) == (16, 8, 128)
        and active_rows.shape == (rows,)
        and key.shape == value.shape == (rows, kv_heads, dim)
        and prefix.shape == output.shape == query.shape
        and prefix_lse.shape in ((rows, heads), (rows, heads, 1))
        and parent_key.shape == parent_value.shape == (rows, 2, kv_heads, dim)
        and parent_key.stride() == parent_value.stride()
    )
    if (
        depth == 2
        and (wide_aligned or (beam_width == 128 and rows >= 512))
        and dim == 128
        and heads == 2 * kv_heads
    ):
        tuned_shape = wide_aligned or rows in (512, 1024)
        full_tile = tuned_shape and kv_heads == 8 and active_rows.numel() == rows
        gqa_tile = 128 if tuned_shape else 64
        _merge_mlu_short_suffix_gqa2[(triton.cdiv(rows * kv_heads, gqa_tile),)](
            query,
            key,
            value,
            prefix,
            prefix_lse,
            parent_key,
            parent_value,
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
            scale,
            rows,
            kv_heads,
            dim,
            gqa_tile,
            full_tile,
            num_warps=1,
            num_stages=2 if tuned_shape else 1,
            bottleneck="io" if tuned_shape else None,
        )
        return

    # Preserve the D1 tile used for the physical KV bucket when query rows shrink.
    tile = 256 if depth == 1 and parent_key.shape[0] >= 512 else 128
    _merge_mlu_short_suffix[(triton.cdiv(rows * heads, tile),)](
        query,
        key,
        value,
        prefix,
        prefix_lse,
        parent_key,
        parent_value,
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
        scale,
        rows,
        heads,
        heads // kv_heads,
        dim,
        depth,
        beam_width,
        beam_width if suffix_width is None else suffix_width,
        tile,
        num_warps=1,
        num_stages=1,
    )
