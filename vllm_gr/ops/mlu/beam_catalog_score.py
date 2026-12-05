# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Score one Catalog Beam child using the full unscaled MLU logits window."""

import torch
import triton
import triton.language as tl
from triton.backends import backends

from vllm_gr.constraints.scoring import INVALID_LOGIT

_HAS_MLU_TRITON = "mlu" in backends
_VOCAB_TILE = 4096
_MAX_PARTIAL_PROGRAMS = 128
_MERGE_ROWS = 8


@triton.jit
def _partial_catalog_stats(
    Logits,
    Stats,
    ROWS: tl.constexpr,
    VOCAB: tl.constexpr,
    TILES: tl.constexpr,
    TILE: tl.constexpr,
):
    offsets = tl.arange(0, TILE)
    for task in range(tl.program_id(0), ROWS * TILES, tl.num_programs(0)):
        row, tile = task // TILES, task % TILES
        token = tile * TILE + offsets
        logits = tl.load(Logits + row * VOCAB + token, token < VOCAB, other=-float("inf")).to(
            tl.float32
        )
        # Detect NaNs by their bits so the error signal also survives fast math.
        bits = logits.to(tl.int32, bitcast=True)
        poisoned = ((bits & 0x7FFFFFFF) > 0x7F800000) | (bits == 0x7F800000)
        clean = tl.where(poisoned, -float("inf"), logits)
        peak = tl.max(clean, axis=0)
        safe_peak = tl.where(peak == -float("inf"), 0.0, peak)
        mass = tl.sum(tl.exp(clean - safe_peak), axis=0)
        tl.store(Stats + task, peak)
        tl.store(Stats + ROWS * TILES + task, mass)
        tl.store(Stats + 2 * ROWS * TILES + task, tl.max(poisoned.to(tl.int32), axis=0))


@triton.jit
def _finish_catalog_scores(
    Logits,
    Tokens,
    Valid,
    Stats,
    Logprobs,
    InvalidRows,
    ROWS: tl.constexpr,
    VOCAB: tl.constexpr,
    TILES: tl.constexpr,
    TILE_WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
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
    poisoned = tl.max(partial_poisoned, axis=1) > 0

    token = tl.load(Tokens + row, valid_row, other=0)
    valid = tl.load(Valid + row, valid_row, other=False) & (token >= 0) & (token < VOCAB)
    selected = tl.load(Logits + row * VOCAB + token, valid, other=0).to(tl.float32)
    logprob = tl.where(poisoned, float("nan"), selected - denominator)
    tl.store(Logprobs + row, tl.where(valid, logprob, INVALID), valid_row)
    tl.store(InvalidRows + row, poisoned, valid_row)


def score_single_child_mlu(
    logits: torch.Tensor, token_ids: torch.Tensor, valid_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return FP32 [rows, 1] logprobs and bool [rows] poisoned-row flags."""
    if (
        not _HAS_MLU_TRITON
        or logits.device.type != "mlu"
        or logits.ndim != 2
        or logits.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    rows, vocab = logits.shape
    if (
        not rows
        or not vocab
        or logits.numel() >= 2**31
        or token_ids.shape != (rows, 1)
        or valid_mask.shape != (rows, 1)
        or token_ids.device != logits.device
        or valid_mask.device != logits.device
        or token_ids.dtype != torch.int32
        or valid_mask.dtype != torch.bool
        or not logits.is_contiguous()
        or not token_ids.is_contiguous()
        or not valid_mask.is_contiguous()
    ):
        return None

    tiles = triton.cdiv(vocab, _VOCAB_TILE)
    stats = torch.empty((3, rows, tiles), device=logits.device, dtype=torch.float32)
    logprobs = torch.empty((rows, 1), device=logits.device, dtype=torch.float32)
    invalid_rows = torch.empty(rows, device=logits.device, dtype=torch.bool)
    _partial_catalog_stats[(min(rows * tiles, _MAX_PARTIAL_PROGRAMS),)](
        logits,
        stats,
        rows,
        vocab,
        tiles,
        _VOCAB_TILE,
        num_warps=1,
        num_stages=1,
    )
    _finish_catalog_scores[(triton.cdiv(rows, _MERGE_ROWS),)](
        logits,
        token_ids,
        valid_mask,
        stats,
        logprobs,
        invalid_rows,
        rows,
        vocab,
        tiles,
        triton.next_power_of_2(tiles),
        _MERGE_ROWS,
        INVALID_LOGIT,
        num_warps=1,
        num_stages=1,
    )
    return logprobs, invalid_rows
