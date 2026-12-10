# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""MLU Catalog Beam score accumulation and terminal payload packing."""

import torch
import triton
import triton.language as tl
from triton.backends import backends

_HAS_MLU_TRITON = "mlu" in backends
_FLOAT_INFINITY_BITS = 0x7F800000


@triton.jit
def _accumulate_candidates(
    Previous,
    Active,
    Logprobs,
    Valid,
    InvalidRows,
    Scores,
    Viable,
    Status,
    WIDTH: tl.constexpr,
    INPUT_WIDTH: tl.constexpr,
    K: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    INF: tl.constexpr,
):
    batch = tl.program_id(0)
    slot = tl.arange(0, BLOCK)
    inside = slot < INPUT_WIDTH * K
    parent = slot // K
    active = tl.load(Active + batch * WIDTH + parent, inside, other=False)
    previous = tl.load(Previous + batch * WIDTH + parent, inside, other=0.0)
    incoming = batch * INPUT_WIDTH * K + slot
    score = previous + tl.load(Logprobs + incoming, inside, other=0.0)
    allowed = active & tl.load(Valid + incoming, inside, other=False)
    bits = score.to(tl.int32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    viable = allowed & (magnitude < INF)
    invalid = tl.load(InvalidRows + batch * INPUT_WIDTH + parent, inside, other=False)
    poisoned = (active & invalid) | (allowed & ((magnitude > INF) | (bits == INF)))
    count = tl.minimum(tl.sum(viable.to(tl.int32), axis=0), OUTPUT_WIDTH)
    status = tl.where(tl.max(poisoned.to(tl.int32), axis=0) != 0, -1, count)
    tl.store(Scores + incoming, score, inside)
    tl.store(Viable + incoming, viable, inside)
    tl.store(Status + batch, status)


def accumulate_compact_scores(
    previous: torch.Tensor,
    active: torch.Tensor,
    logprobs: torch.Tensor,
    valid: torch.Tensor,
    invalid_rows: torch.Tensor,
    batch: int,
    input_width: int,
    output_width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Keep the original FP32 add, viability mask and per-request status."""
    _, k = logprobs.shape
    size = input_width * k
    if not _HAS_MLU_TRITON or k not in (1, 2) or not 0 < size <= 1024:
        return None
    width = previous.numel() // batch
    scores = torch.empty((batch, input_width, k), dtype=torch.float32, device=previous.device)
    viable = torch.empty_like(scores, dtype=torch.bool)
    status = torch.empty(batch, dtype=torch.int32, device=previous.device)
    _accumulate_candidates[(batch,)](
        previous,
        active,
        logprobs,
        valid,
        invalid_rows,
        scores,
        viable,
        status,
        width,
        input_width,
        k,
        output_width,
        triton.next_power_of_2(size),
        _FLOAT_INFINITY_BITS,
        num_warps=1,
        num_stages=1,
    )
    return scores, viable, status


@triton.jit
def _pack_single_child(
    Tokens,
    RankedScores,
    Order,
    Status,
    Prefixes,
    History,
    Output,
    WIDTH: tl.constexpr,
    INPUT_WIDTH: tl.constexpr,
    LIMIT: tl.constexpr,
    ORDER_STRIDE: tl.constexpr,
    PAYLOAD: tl.constexpr,
    WITH_HISTORY: tl.constexpr,
    WITH_SCORES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    rank = tl.arange(0, BLOCK)
    valid = rank < LIMIT
    parent = tl.load(Order + batch * ORDER_STRIDE + rank, valid, other=0).to(tl.int32)
    source = batch * WIDTH + parent
    base = Output + batch * PAYLOAD
    tl.store(base, tl.load(Status + batch))
    tl.store(base + 1 + rank * 3, tl.load(Prefixes + source * 3, valid, other=0), valid)
    tl.store(base + 2 + rank * 3, tl.load(Prefixes + source * 3 + 1, valid, other=0), valid)
    token = tl.load(Tokens + batch * INPUT_WIDTH + parent, valid, other=0)
    tl.store(base + 3 + rank * 3, token, valid)
    score_offset: tl.constexpr = 1 + LIMIT * (6 if WITH_HISTORY else 3)
    if WITH_HISTORY:
        history = base + 1 + LIMIT * 3 + rank * 3
        tl.store(history, tl.load(History + source * 3, valid, other=0), valid)
        tl.store(history + 1, tl.load(History + source * 3 + 1, valid, other=0), valid)
        tl.store(history + 2, parent, valid)
    if WITH_SCORES:
        score = tl.load(RankedScores + batch * INPUT_WIDTH + parent, valid, other=0.0)
        tl.store(base + score_offset + rank, score.to(tl.int32, bitcast=True), valid)


def pack_single_child_terminal(
    tokens: torch.Tensor,
    ranked_scores: torch.Tensor,
    order: torch.Tensor,
    status: torch.Tensor,
    prefixes: torch.Tensor,
    history: torch.Tensor,
    *,
    with_history: bool,
    with_scores: bool,
) -> torch.Tensor | None:
    """Serialize the existing stable order and FP32 score bits in one launch."""
    batch, limit = order.shape
    _, input_width = ranked_scores.shape
    if not _HAS_MLU_TRITON or not 0 < limit <= input_width <= 1024:
        return None
    width = prefixes.shape[0] // batch
    payload = 1 + limit * (3 + 3 * with_history + with_scores)
    output = torch.empty((batch, payload), dtype=torch.int32, device=tokens.device)
    _pack_single_child[(batch,)](
        tokens,
        ranked_scores,
        order,
        status,
        prefixes,
        history,
        output,
        width,
        input_width,
        limit,
        order.stride(0),
        payload,
        with_history,
        with_scores,
        triton.next_power_of_2(limit),
        num_warps=1,
        num_stages=1,
    )
    return output
