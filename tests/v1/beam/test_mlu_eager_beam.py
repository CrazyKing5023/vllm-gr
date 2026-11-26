# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare the MLU eager operator logic with the independent CPU Beam oracle."""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from types import ModuleType

import numpy as np
import pytest
import torch

from tests.helpers.paths import REPO_ROOT
from vllm_gr.constraints.backend import INVALID_LOGIT, ConstraintOutput
from vllm_gr.v1.beam.cpu_reference import (
    BeamReferenceBeam,
    BeamReferenceOutputSequence,
    BeamReferenceState,
    normalize_constraint_candidates,
    select_final_sequences,
    select_initial_beams,
    select_next_beams,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture  # type: ignore[misc]
def ops(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, ModuleType]:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "plugins" / "mlu" / "src"))
    return import_module("vllm_gr_mlu.beam"), import_module("vllm_gr_mlu.kv")


@pytest.mark.parametrize("width", [1, 4, 32, 128])  # type: ignore[misc]
@pytest.mark.parametrize("budget", [1, 2, 3])  # type: ignore[misc]
def test_beam_steps_match_cpu_reference(
    ops: tuple[ModuleType, ModuleType], width: int, budget: int
) -> None:
    beam, _ = ops
    actual = None
    reference: BeamReferenceState | None = None
    for step in range(budget):
        rows = 1 if step == 0 else width
        live = 1 if reference is None else reference.items[0].num_active_beams
        tokens = torch.arange(rows * 4, dtype=torch.int32).reshape(rows, 4) + 1 + step * 512
        scores = torch.tensor([-1.0, -1.0, -2.0, -4.0]).expand(rows, -1).clone()
        valid = torch.ones((rows, 4), dtype=torch.bool)
        valid[1::2, 2:] = False
        # Non-finite scores in inactive rows or padding must never poison the stage.
        scores[live:] = float("nan")
        scores[~valid] = float("nan")
        item = normalize_constraint_candidates(
            item_index=0,
            parent_beam_indices=np.arange(live),
            token_ids=tokens[:live].numpy(),
            logprobs=scores[:live].numpy(),
            valid_mask=valid[:live].numpy(),
        )
        final = step == budget - 1
        actual = beam.select_beams(
            ConstraintOutput(tokens, scores, valid), previous=actual, width=width, final=final
        )
        assert not actual.device_error.item()
        assert actual.final is final
        if final:
            expected: Sequence[BeamReferenceBeam | BeamReferenceOutputSequence] = (
                select_final_sequences(
                    reference,
                    (item,),
                    beam_width=width,
                    num_return_sequences=width,
                    stop_token_ids=(1, 2),
                    ignore_stop_tokens=True,
                )
                .items[0]
                .sequences
            )
        else:
            if reference is None:
                reference = select_initial_beams((item,), beam_width=width, ignore_stop_tokens=True)
            else:
                reference = select_next_beams(reference, (item,), ignore_stop_tokens=True)
            expected = [beam for beam in reference.items[0].beams if beam.is_active]
        mask = actual.valid_mask
        assert mask.tolist() == [True] * len(expected) + [False] * (width - len(expected))
        assert actual.token_ids[mask].tolist() == [list(item.token_ids) for item in expected]
        assert actual.parent_ids[mask].tolist() == [
            list(item.parent_beam_indices) for item in expected
        ]
        assert actual.scores[mask].tolist() == [item.cumulative_logprob for item in expected]
        assert actual.scores[~mask].isneginf().all()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])  # type: ignore[misc]
def test_valid_nonfinite_candidate_fails_the_stage(
    ops: tuple[ModuleType, ModuleType], value: float
) -> None:
    beam, _ = ops
    candidates = ConstraintOutput(
        torch.tensor([[3, 5]], dtype=torch.int32),
        torch.tensor([[value, INVALID_LOGIT]]),
        torch.tensor([[True, True]]),
    )
    result = beam.select_beams(candidates, previous=None, width=2, final=True)
    assert result.device_error.item()
    assert not result.valid_mask.any()


def test_finite_historical_padding_value_can_win(ops: tuple[ModuleType, ModuleType]) -> None:
    beam, _ = ops
    candidates = ConstraintOutput(
        torch.tensor([[3, 5]], dtype=torch.int32),
        torch.tensor([[0.0, INVALID_LOGIT]]),
        torch.tensor([[False, True]]),
    )
    result = beam.select_beams(candidates, previous=None, width=4, final=True)
    assert not result.device_error.item()
    assert result.valid_mask.tolist() == [True, False, False, False]
    assert result.token_ids.flatten().tolist() == [5, 0, 0, 0]
    decode = ConstraintOutput(
        candidates.token_ids.repeat(4, 1),
        candidates.logprobs.repeat(4, 1),
        candidates.valid_mask.repeat(4, 1),
    )
    with pytest.raises(ValueError, match="cannot advance a terminal selection"):
        beam.select_beams(decode, previous=result, width=4, final=True)


def test_suffix_reorder_preserves_other_slots_and_unused_steps(
    ops: tuple[ModuleType, ModuleType],
) -> None:
    _, kv = ops
    pool = torch.arange(2 * 4 * 2 * 3 * 2, dtype=torch.float16).reshape(2, 4, 2, 3, 2)
    before = pool.clone()
    scratch = torch.full_like(pool[1], -1)
    parents = torch.tensor([2, 2, 0, 999], dtype=torch.int32)
    valid = torch.tensor([True, True, True, False])
    kv.reorder_suffix_(pool[1], scratch, parents, valid, length=2)
    torch.testing.assert_close(pool[0], before[0])
    torch.testing.assert_close(pool[1, :3, :, :2], before[1, [2, 2, 0], :, :2])
    assert not pool[1, 3, :, :2].any()
    torch.testing.assert_close(pool[1, :, :, 2:], before[1, :, :, 2:])
    assert (scratch[:, :, 2:] == -1).all()
    before_empty = pool.clone()
    kv.reorder_suffix_(pool[1], scratch, parents, valid, length=0)
    torch.testing.assert_close(pool, before_empty)
    with pytest.raises(ValueError, match="separate"):
        kv.reorder_suffix_(pool[1], pool[1], parents, valid, length=1)
