# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Fixed-width, single-request eager Beam selection for ignore-eos execution."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm_gr.constraints.backend import ConstraintOutput

from .constraints.selection import MAX_ROWS, MAX_TOP_K


@dataclass(frozen=True, slots=True)
class EagerBeamSelection:
    token_ids: torch.Tensor  # int32 [width, generated]
    parent_ids: torch.Tensor  # int32 [width, generated]; final column is the KV reorder map
    scores: torch.Tensor  # float32 [width]
    valid_mask: torch.Tensor  # bool [width]; padded rows are never active
    device_error: torch.Tensor  # bool scalar; sampled by the control receipt, not here
    final: bool


@torch.inference_mode()
def select_beams(
    candidates: ConstraintOutput,
    *,
    previous: EagerBeamSelection | None,
    width: int,
    final: bool,
) -> EagerBeamSelection:
    """Rank candidates in canonical parent-major order without a Host readback.

    The prefill root is one row. Decode accepts exactly ``width`` physical
    rows in execution order; an inactive parent contributes no candidates.
    Non-terminal winners are grouped by parent, while terminal winners keep
    score order. EOS filtering and dynamic widths are outside this primitive.
    """
    if type(width) is not int or not 1 <= width <= MAX_ROWS:
        raise ValueError(f"MLU Beam width must be in [1, {MAX_ROWS}]")
    if type(final) is not bool:
        raise ValueError("MLU Beam final must be bool")
    tokens, logprobs, valid = candidates.token_ids, candidates.logprobs, candidates.valid_mask
    rows = 1 if previous is None else width
    if (
        tokens.ndim != 2
        or tokens.shape[0] != rows
        or not 1 <= tokens.shape[1] <= MAX_TOP_K
        or tokens.shape != logprobs.shape
        or tokens.shape != valid.shape
        or tokens.dtype != torch.int32
        or logprobs.dtype != torch.float32
        or valid.dtype != torch.bool
        or not (tokens.device == logprobs.device == valid.device)
    ):
        raise ValueError("MLU Beam candidates have incompatible shape, dtype, or placement")
    device = tokens.device
    if previous is None:
        cumulative = logprobs
        failed = torch.zeros((), dtype=torch.bool, device=device)
    else:
        if previous.final:
            raise ValueError("MLU Beam cannot advance a terminal selection")
        if (
            previous.token_ids.shape not in ((width, 1), (width, 2))
            or previous.parent_ids.shape != previous.token_ids.shape
            or previous.scores.shape != (width,)
            or previous.valid_mask.shape != (width,)
            or previous.device_error.ndim != 0
            or previous.token_ids.dtype != torch.int32
            or previous.parent_ids.dtype != torch.int32
            or previous.scores.dtype != torch.float32
            or previous.valid_mask.dtype != torch.bool
            or previous.device_error.dtype != torch.bool
            or any(
                tensor.device != device
                for tensor in (
                    previous.token_ids,
                    previous.parent_ids,
                    previous.scores,
                    previous.valid_mask,
                    previous.device_error,
                )
            )
        ):
            raise ValueError(
                "MLU Beam Decode requires matching state with one or two generated tokens"
            )
        if previous.token_ids.shape[1] == 2 and not final:
            raise ValueError("the third MLU Beam step must be terminal")
        valid = valid & previous.valid_mask[:, None]
        cumulative = logprobs + previous.scores[:, None]
        failed = previous.device_error

    # Non-finite values in eligible slots are protocol errors, not evidence
    # of padding. Only device-side scalar state is produced on this path.
    failed = failed | (valid & (~cumulative.isfinite() | (tokens < 0))).any()
    rank_scores = cumulative.masked_fill(~valid | failed, float("-inf")).flatten()
    flat = rank_scores.argsort(descending=True, stable=True)[:width]
    ranked_count = flat.numel()
    if ranked_count < width:
        flat = torch.cat((flat, flat.new_zeros(width - ranked_count)))
    parents = flat // tokens.shape[1]
    winning = (
        valid.flatten().index_select(0, flat)
        & ~failed
        & (torch.arange(width, device=device) < ranked_count)
    )
    if not final:
        grouped = parents.masked_fill(~winning, rows).argsort(stable=True)
        flat = flat.index_select(0, grouped)
        parents = parents.index_select(0, grouped)
        winning = winning.index_select(0, grouped)

    token_history = tokens.flatten().index_select(0, flat)[:, None]
    parent_history = parents.to(torch.int32)[:, None]
    if previous is not None:
        token_history = torch.cat(
            (previous.token_ids.index_select(0, parents), token_history), dim=1
        )
        parent_history = torch.cat(
            (previous.parent_ids.index_select(0, parents), parent_history), dim=1
        )
    return EagerBeamSelection(
        token_ids=token_history.masked_fill(~winning[:, None], 0),
        parent_ids=parent_history.masked_fill(~winning[:, None], 0),
        scores=rank_scores.index_select(0, flat).masked_fill(~winning, float("-inf")),
        valid_mask=winning,
        device_error=failed,
        final=final,
    )
