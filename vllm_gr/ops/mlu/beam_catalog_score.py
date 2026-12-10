# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Score selected Catalog Beam tokens using the complete MLU logits window."""

import torch
import triton
import triton.language as tl
from triton.backends import backends

from vllm_gr.constraints.scoring import INVALID_LOGIT

_HAS_MLU_TRITON = "mlu" in backends
_VOCAB_TILE = 4096
_MAX_PARTIAL_PROGRAMS = 128
_MERGE_ROWS = 8
_MAX_SELECTED_TOKENS = 128


@triton.jit
def _temperature_divisor(Temperatures, row, mask, TEMPERATURES: tl.constexpr):
    if TEMPERATURES == 1:
        temperature = tl.load(Temperatures)
    else:
        temperature = tl.load(Temperatures + row, mask, other=1.0)
    return tl.where(temperature == 0, 1.0, temperature)


@triton.jit
def _poisoned(logits):
    bits = logits.to(tl.int32, bitcast=True)
    return ((bits & 0x7FFFFFFF) > 0x7F800000) | (bits == 0x7F800000)


@triton.jit
def _partial_catalog_stats(
    Logits,
    Temperatures,
    Stats,
    ROWS: tl.constexpr,
    VOCAB: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    TILES: tl.constexpr,
    TILE: tl.constexpr,
    TEMPERATURES: tl.constexpr,
):
    offsets = tl.arange(0, TILE)
    for task in range(tl.program_id(0), ROWS * TILES, tl.num_programs(0)):
        row, tile = task // TILES, task % TILES
        token = tile * TILE + offsets
        logits = tl.load(Logits + row * ROW_STRIDE + token, token < VOCAB, other=-float("inf")).to(
            tl.float32
        )
        # Track original NaN/+Inf separately from overflow during scaling.
        # A poisoned original row is an error even if it has no legal tokens.
        raw_poison = _poisoned(logits)
        if TEMPERATURES == 0:
            scaled_poison = raw_poison
        else:
            divisor = _temperature_divisor(Temperatures, row, True, TEMPERATURES)
            logits = tl.div_rn(logits, divisor)
            scaled_poison = _poisoned(logits) | raw_poison
        clean = tl.where(scaled_poison, -float("inf"), logits)
        peak = tl.max(clean, axis=0)
        safe_peak = tl.where(peak == -float("inf"), 0.0, peak)
        mass = tl.sum(tl.exp(clean - safe_peak), axis=0)
        tl.store(Stats + task, peak)
        tl.store(Stats + ROWS * TILES + task, mass)
        if TEMPERATURES == 0:
            poison = tl.max(raw_poison.to(tl.int32), axis=0) * 2
        else:
            poison_code = tl.maximum(raw_poison.to(tl.int32) * 2, scaled_poison.to(tl.int32))
            poison = tl.max(poison_code, axis=0)
        tl.store(Stats + 2 * ROWS * TILES + task, poison)


@triton.jit
def _max_with_nan(lhs, rhs):
    return tl.maximum(lhs, rhs, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _partial_unit_bf16_stats(
    Logits,
    Stats,
    ROWS: tl.constexpr,
    VOCAB: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    TILES: tl.constexpr,
    TILE: tl.constexpr,
):
    offsets = tl.arange(0, TILE)
    for task in range(tl.program_id(0), ROWS * TILES, tl.num_programs(0)):
        row, tile = task // TILES, task % TILES
        token = tile * TILE + offsets
        logits = tl.load(Logits + row * ROW_STRIDE + token, token < VOCAB, other=-float("inf")).to(
            tl.float32
        )
        # A NaN-propagating max detects NaN and +Inf on the common path.
        # Sanitize only the affected tiles with the original FP32 operations.
        peak = tl.reduce(logits, 0, _max_with_nan)
        poison = _poisoned(peak)
        if poison:
            clean = tl.where(_poisoned(logits), -float("inf"), logits)
            peak = tl.max(clean, axis=0)
        else:
            clean = logits
        safe_peak = tl.where(peak == -float("inf"), 0.0, peak)
        mass = tl.sum(tl.exp(clean - safe_peak), axis=0)
        tl.store(Stats + task, peak)
        tl.store(Stats + ROWS * TILES + task, mass)
        tl.store(Stats + 2 * ROWS * TILES + task, poison.to(tl.int32) * 2)


@triton.jit
def _finish_catalog_scores(
    Logits,
    Tokens,
    Valid,
    Temperatures,
    Stats,
    Logprobs,
    InvalidRows,
    ROWS: tl.constexpr,
    VOCAB: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    VOCAB_OFFSET: tl.constexpr,
    TILES: tl.constexpr,
    TILE_WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_CANDIDATES: tl.constexpr,
    TEMPERATURES: tl.constexpr,
    INVALID: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    tile = tl.arange(0, TILE_WIDTH)
    valid_row = row < ROWS
    offset = row[:, None] * TILES + tile[None, :]
    mask = valid_row[:, None] & (tile[None, :] < TILES)
    partial_peak = tl.load(Stats + offset, mask, other=-float("inf"))
    partial_mass = tl.load(Stats + ROWS * TILES + offset, mask, other=0)
    partial_poisoned = tl.load(Stats + 2 * ROWS * TILES + offset, mask, other=0)

    peak = tl.max(partial_peak, axis=1)
    nonempty = peak != -float("inf")
    safe_peak = tl.where(nonempty, peak, 0.0)
    mass = tl.sum(partial_mass * tl.exp(partial_peak - safe_peak[:, None]), axis=1)
    denominator = safe_peak + tl.log(tl.where(nonempty, mass, 1.0))
    poison_code = tl.max(partial_poisoned, axis=1)

    if TOP_K == 1:
        token = tl.load(Tokens + row, valid_row, other=0) - VOCAB_OFFSET
        valid = tl.load(Valid + row, valid_row, other=False) & (token >= 0) & (token < VOCAB)
        selected = tl.load(Logits + row * ROW_STRIDE + token, valid, other=0).to(tl.float32)
        if TEMPERATURES != 0:
            divisor = _temperature_divisor(Temperatures, row, valid_row, TEMPERATURES)
            selected = tl.div_rn(selected, divisor)
        logprob = tl.where(poison_code > 0, float("nan"), selected - denominator)
        tl.store(Logprobs + row, tl.where(valid, logprob, INVALID), valid_row)
    else:
        slot = tl.arange(0, BLOCK_CANDIDATES)
        candidate = row[:, None] * TOP_K + slot[None, :]
        in_output = valid_row[:, None] & (slot[None, :] < TOP_K)
        token = tl.load(Tokens + candidate, in_output, other=0) - VOCAB_OFFSET
        valid = tl.load(Valid + candidate, in_output, other=False) & (token >= 0) & (token < VOCAB)
        selected = tl.load(Logits + row[:, None] * ROW_STRIDE + token, valid, other=0).to(
            tl.float32
        )
        if TEMPERATURES != 0:
            divisor = _temperature_divisor(Temperatures, row, valid_row, TEMPERATURES)
            selected = tl.div_rn(selected, divisor[:, None] if TEMPERATURES != 1 else divisor)
        logprob = tl.where(poison_code[:, None] > 0, float("nan"), selected - denominator[:, None])
        tl.store(Logprobs + candidate, tl.where(valid, logprob, INVALID), in_output)
    tl.store(InvalidRows + row, poison_code >= 2, valid_row)


def score_selected_tokens_mlu(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    temperatures: torch.Tensor | None = None,
    *,
    vocab_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Score preselected IDs and return original-window poisoned-row flags.

    The caller owns candidate order and structural validity. Temperatures
    may be shared or per row and must be finite and non-negative. Columns
    are contiguous within each row; a view may keep the original row stride.
    Candidate IDs remain global and the offset locates the first column.
    """
    if (
        not _HAS_MLU_TRITON
        or logits.device.type != "mlu"
        or logits.ndim != 2
        or logits.dtype not in (torch.bfloat16, torch.float32)
        or token_ids.ndim != 2
    ):
        return None
    rows, vocab = logits.shape
    row_stride = logits.stride(0)
    top_k = token_ids.shape[1]
    if (
        not rows
        or not vocab
        or logits.stride(1) != 1
        or row_stride < vocab
        or (rows - 1) * row_stride + vocab >= 2**31
        or type(vocab_offset) is not int
        or not 0 <= vocab_offset <= 2**31 - vocab
        or not 1 <= top_k <= _MAX_SELECTED_TOKENS
        or token_ids.shape[0] != rows
        or valid_mask.shape != token_ids.shape
        or token_ids.device != logits.device
        or valid_mask.device != logits.device
        or token_ids.dtype != torch.int32
        or valid_mask.dtype != torch.bool
        or not token_ids.is_contiguous()
        or not valid_mask.is_contiguous()
    ):
        return None
    temperature_count = 0
    if temperatures is not None:
        if (
            temperatures.ndim != 1
            or temperatures.numel() not in (1, rows)
            or temperatures.dtype != torch.float32
            or temperatures.device != logits.device
            or not temperatures.is_contiguous()
        ):
            return None
        temperature_count = temperatures.numel()
    temperature_ptr = logits if temperatures is None else temperatures

    tiles = triton.cdiv(vocab, _VOCAB_TILE)
    stats = torch.empty((3, rows, tiles), device=logits.device, dtype=torch.float32)
    logprobs = torch.empty_like(token_ids, dtype=torch.float32)
    invalid_rows = torch.empty(rows, device=logits.device, dtype=torch.bool)
    partial_grid = (min(rows * tiles, _MAX_PARTIAL_PROGRAMS),)
    if top_k == 1 and temperature_count == 0 and logits.dtype == torch.bfloat16:
        _partial_unit_bf16_stats[partial_grid](
            logits,
            stats,
            rows,
            vocab,
            row_stride,
            tiles,
            _VOCAB_TILE,
            num_warps=1,
            num_stages=1,
        )
    else:
        _partial_catalog_stats[partial_grid](
            logits,
            temperature_ptr,
            stats,
            rows,
            vocab,
            row_stride,
            tiles,
            _VOCAB_TILE,
            temperature_count,
            num_warps=1,
            num_stages=1,
        )
    _finish_catalog_scores[(triton.cdiv(rows, _MERGE_ROWS),)](
        logits,
        token_ids,
        valid_mask,
        temperature_ptr,
        stats,
        logprobs,
        invalid_rows,
        rows,
        vocab,
        row_stride,
        vocab_offset,
        tiles,
        triton.next_power_of_2(tiles),
        _MERGE_ROWS,
        top_k,
        triton.next_power_of_2(top_k),
        temperature_count,
        INVALID_LOGIT,
        num_warps=1,
        num_stages=1,
    )
    return logprobs, invalid_rows


def score_single_child_mlu(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    vocab_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Score one child at unit temperature using the shared operator."""
    if token_ids.ndim != 2 or token_ids.shape[1] != 1:
        return None
    return score_selected_tokens_mlu(logits, token_ids, valid_mask, vocab_offset=vocab_offset)
