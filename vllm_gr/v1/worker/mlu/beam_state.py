# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Device-resident state for an eager Beam batch."""

from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING

import torch

from vllm_gr.config.models import CONSTRAINT_TABLE_MAX_DECODE_STEPS
from vllm_gr.constraints.backend import ConstraintBackend, ConstraintMetadata
from vllm_gr.constraints.mlu_backend import MLUConstraintBackend
from vllm_gr.ops.unconstrained_topk import select_unconstrained_candidates
from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchFailure,
    BeamOutputOptions,
    BeamOutputSequence,
)

from .streaming_head import CompactBeamScores

if TYPE_CHECKING:
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView


_TRITON_AVAILABLE = find_spec("triton") is not None


class MLUBeamState:
    """Carry raw prefixes, scores and parent history between model forwards.

    Prefill supplies one row per request. Decode can retain fixed-capacity
    tensors while selecting only the rows in the stage's Beam schedule.
    Parent indices remain request-local, including in the terminal history.
    """

    def __init__(
        self,
        *,
        device: torch.device,
        beam_width: int,
        temperature: float,
        trie_id: int | tuple[int, ...] | None = None,
        batch_size: int = 1,
        steps: int = CONSTRAINT_TABLE_MAX_DECODE_STEPS,
    ) -> None:
        if beam_width < 1 or batch_size < 1:
            raise ValueError("Beam width and batch size must be positive")
        if isinstance(trie_id, tuple) and len(trie_id) != batch_size:
            raise ValueError("MLU Beam requires one Trie selector per request")
        if type(steps) is not int or steps < 1:
            raise ValueError("MLU Beam steps must be a positive integer")
        self.beam_width = beam_width
        self.batch_size = batch_size
        self._steps = steps
        self._step = 0
        self._active_counts = (1,) * batch_size
        rows = batch_size * beam_width
        self._prefixes = torch.zeros(
            (rows, max(steps, CONSTRAINT_TABLE_MAX_DECODE_STEPS)),
            dtype=torch.int32,
            device=device,
        )
        self._parent_history = torch.zeros_like(self._prefixes)
        self._scores = torch.zeros(rows, dtype=torch.float32, device=device)
        self._temperature = torch.tensor([temperature], dtype=torch.float32, device=device)
        self._unscaled_temperature = temperature in (0.0, 1.0)
        self._trie_ids = None
        if trie_id is not None:
            selectors = trie_id if isinstance(trie_id, tuple) else (trie_id,) * batch_size
            self._trie_ids = torch.tensor(
                selectors, dtype=torch.int32, device=device
            ).repeat_interleave(beam_width)
        self._row_offsets = (
            torch.arange(0, rows, beam_width, device=device)[:, None] if batch_size > 1 else None
        )
        self.input_ids = torch.zeros(rows, dtype=torch.int32, device=device)
        self.parent_ids = torch.zeros_like(self.input_ids)
        self.active_mask = torch.zeros(rows, dtype=torch.bool, device=device)
        self.active_mask[::beam_width] = True

    @property
    def _active_count(self) -> int:
        return sum(self._active_counts)

    @property
    def active_prefixes(self) -> torch.Tensor:
        if self.batch_size != 1:
            raise RuntimeError("Native Beam replay requires a single request")
        return self._prefixes[: self._active_count, : self._step]

    @property
    def batch_prefixes(self) -> torch.Tensor:
        return self._prefixes.view(self.batch_size, self.beam_width, -1)[:, :, : self._step]

    @property
    def active_counts(self) -> tuple[int, ...]:
        return self._active_counts

    @property
    def device_memory_bytes(self) -> int:
        """Persistent storage owned by an active Beam state."""
        selector_bytes = self._trie_ids.nbytes if self._trie_ids is not None else 0
        offsets_bytes = self._row_offsets.nbytes if self._row_offsets is not None else 0
        return (
            selector_bytes
            + offsets_bytes
            + sum(
                tensor.numel() * tensor.element_size()
                for tensor in (
                    self._prefixes,
                    self._parent_history,
                    self._scores,
                    self._temperature,
                    self.input_ids,
                    self.parent_ids,
                    self.active_mask,
                )
            )
        )

    @torch.no_grad()
    def advance(
        self,
        logits: torch.Tensor | CompactBeamScores,
        backend: ConstraintBackend | None,
        *,
        item_index: int,
        execution: BeamBatchExecutionView | None = None,
    ) -> BeamBatchFailure | None:
        """Advance every request or return an atomic failure with its item index."""
        tokens, scores, viable, status, output_width, candidate_width = self._selection_inputs(
            logits, backend, execution
        )
        counts = (int(status.item()),) if self.batch_size == 1 else tuple(status.tolist())
        failure = self._batch_failure(counts, item_index)
        if failure is not None:
            return failure
        use_parent_order = (
            execution is not None
            and self._step == 1
            and output_width == self.beam_width
            and isinstance(logits, torch.Tensor)
            and isinstance(backend, MLUConstraintBackend)
            and candidate_width < execution.candidate_top_k
            and scores.shape[1] * candidate_width == output_width
            and all(count == output_width for count in counts)
        )
        self._select(
            tokens,
            scores,
            viable,
            output_width,
            candidate_width,
            use_parent_order=use_parent_order,
        )
        self._step += 1
        self._active_counts = counts
        return None

    @torch.no_grad()
    def finish(
        self,
        logits: torch.Tensor | CompactBeamScores,
        backend: ConstraintBackend | None,
        options: BeamOutputOptions,
        *,
        item_index: int,
        execution: BeamBatchExecutionView | None = None,
    ) -> tuple[tuple[BeamOutputSequence, ...], ...] | BeamBatchFailure:
        """Read the last stage in one transfer without committing continuation state."""
        payload, limit = self.pack_terminal(logits, backend, options, execution=execution)
        return self.unpack_terminal(payload.cpu(), limit, options, item_index=item_index)

    @torch.no_grad()
    def pack_terminal(
        self,
        logits: torch.Tensor | CompactBeamScores,
        backend: ConstraintBackend | None,
        options: BeamOutputOptions,
        *,
        execution: BeamBatchExecutionView | None = None,
    ) -> tuple[torch.Tensor, int]:
        """Pack all terminal fields on the device without waiting for the host."""
        if self._step != self._steps - 1:
            raise RuntimeError("MLU Beam terminal output requires the final stage")
        tokens, scores, viable, status, output_width, candidate_width = self._selection_inputs(
            logits, backend, execution
        )
        limit = min(output_width, options.num_return_sequences)
        return self._pack_terminal(
            tokens, scores, viable, status, limit, candidate_width, options
        ), limit

    def unpack_terminal(
        self,
        payload: torch.Tensor,
        limit: int,
        options: BeamOutputOptions,
        *,
        item_index: int,
    ) -> tuple[tuple[BeamOutputSequence, ...], ...] | BeamBatchFailure:
        """Materialize the completed CPU transfer once the copy is ready."""
        counts = tuple(payload[:, 0].tolist())
        failure = self._batch_failure(counts, item_index)
        if failure is not None:
            return failure

        num_ids = limit * self._steps
        tokens_start, tokens_end = 1, 1 + num_ids
        tokens_cpu = payload[:, tokens_start:tokens_end].reshape(
            self.batch_size, limit, self._steps
        )
        offset = tokens_end
        parents_cpu = None
        if options.include_parent_beam_indices:
            parents_cpu = payload[:, offset : offset + num_ids].reshape_as(tokens_cpu)
            offset += num_ids
        scores_cpu = (
            payload[:, offset:].view(torch.float32) if options.include_cumulative_logprob else None
        )

        output = []
        for index, count in enumerate(counts):
            size = min(count, limit)
            paths = tokens_cpu[index, :size].tolist()
            parents = parents_cpu[index, :size].tolist() if parents_cpu is not None else [()] * size
            values = scores_cpu[index, :size].tolist() if scores_cpu is not None else [None] * size
            output.append(
                tuple(
                    BeamOutputSequence(tuple(path), value, tuple(history), "length", None)
                    for path, value, history in zip(paths, values, parents, strict=True)
                )
            )
        return tuple(output)

    def _selection_inputs(
        self,
        logits: torch.Tensor | CompactBeamScores,
        backend: ConstraintBackend | None,
        execution: BeamBatchExecutionView | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        step = self._step
        if step == self._steps:
            raise RuntimeError("Beam generation already completed")
        if backend is not None and self._steps != CONSTRAINT_TABLE_MAX_DECODE_STEPS:
            raise ValueError("MLU catalog Beam requires a complete catalog path")
        width, batch = self.beam_width, self.batch_size
        if execution is None:
            input_width = width if step else 1
            output_width = candidate_width = width
        else:
            if (
                execution.stage_index != step
                or execution.beam_width != width
                or execution.batch_size != batch
            ):
                raise ValueError("MLU Beam execution view disagrees with the active stage")
            input_width = execution.input_width
            output_width = execution.output_width
            candidate_width = execution.candidate_top_k
        if output_width > input_width * candidate_width:
            raise ValueError("MLU Beam candidate expansion cannot fill the stage width")

        rows = batch * input_width
        if isinstance(logits, CompactBeamScores):
            candidates = logits.candidates
            invalid_rows = logits.invalid_rows
            if candidates.token_ids.shape != (rows, candidate_width):
                raise ValueError("MLU compact candidate shape disagrees with the active stage")
        else:
            if (
                step
                and logits.ndim == 2
                and logits.shape[0] == batch * width
                and input_width < width
            ):
                # The native model can retain its fixed physical decode shape.
                logits = logits.reshape(batch, width, -1)[:, :input_width].reshape(rows, -1)
                logits = logits.contiguous()
            if (
                logits.ndim != 2
                or logits.shape[0] != rows
                or logits.device != self._prefixes.device
            ):
                raise ValueError(f"MLU Beam expected {rows} logits rows on {self._prefixes.device}")
            if backend is None:
                candidates = select_unconstrained_candidates(
                    logits, self._temperature, candidate_width
                )
                invalid_rows = (logits.isnan() | logits.eq(float("inf"))).any(dim=1)
            else:
                metadata = self.constraint_metadata(input_width, candidate_width)
                compact = None
                if (
                    step == self._steps - 1
                    and output_width <= input_width
                    and logits.device.type == "mlu"
                    and isinstance(backend, MLUConstraintBackend)
                ):
                    compact = backend.select_single_child_admitted(
                        logits, metadata, unscaled=self._unscaled_temperature
                    )
                if compact is not None:
                    candidates, invalid_rows = compact
                    candidate_width = 1
                elif logits.device.type == "mlu" and isinstance(backend, MLUConstraintBackend):
                    if step == 1:
                        # The retained rectangular bucket must still have enough
                        # slots for the required output, even when some are masked.
                        min_candidates = (output_width + input_width - 1) // input_width
                        candidates, invalid_rows = backend.select_compact_decode_admitted(
                            logits,
                            metadata,
                            min_candidates_per_parent=min_candidates,
                            unscaled=self._unscaled_temperature,
                        )
                        candidate_width = candidates.token_ids.shape[1]
                    else:
                        candidates, invalid_rows = backend.select_admitted_with_invalid_rows(
                            logits, metadata, unscaled=self._unscaled_temperature
                        )
                else:
                    select = backend.select
                    if metadata.trie_ids is not None:
                        # EngineCore validates the request's selector before dispatch.
                        select = getattr(backend, "select_admitted", select)
                    candidates = select(logits, metadata)
                    # Inspect the full window even for a beam with zero legal tokens.
                    invalid_rows = (logits.isnan() | logits.eq(float("inf"))).any(dim=1)

        if (
            _TRITON_AVAILABLE
            and step > 0
            and isinstance(logits, torch.Tensor)
            and logits.device.type == "mlu"
            and isinstance(backend, MLUConstraintBackend)
            and self._unscaled_temperature
            and candidate_width in (1, 2)
        ):
            from vllm_gr.ops.mlu.beam_sampling import accumulate_compact_scores

            compact = accumulate_compact_scores(
                self._scores,
                self.active_mask,
                candidates.logprobs,
                candidates.valid_mask,
                invalid_rows,
                batch,
                input_width,
                output_width,
            )
            if compact is not None:
                scores, viable, status = compact
                return (
                    candidates.token_ids.view(batch, -1),
                    scores,
                    viable,
                    status,
                    output_width,
                    candidate_width,
                )

        active = self.active_mask.view(batch, width)[:, :input_width]
        candidate_shape = (batch, input_width, candidate_width)
        allowed = candidates.valid_mask.view(candidate_shape) & active[..., None]
        scores = self._scores.view(batch, width)[:, :input_width, None] + candidates.logprobs.view(
            candidate_shape
        )
        viable = allowed & scores.isfinite()
        # A structurally legal -inf logprob only removes that candidate.
        poisoned = (invalid_rows.view_as(active) & active).any(dim=1)
        poisoned |= (allowed & (scores.isnan() | scores.eq(float("inf")))).any(dim=(1, 2))
        count = viable.sum(dim=(1, 2), dtype=torch.int32).clamp_max(output_width)
        status = count.masked_fill(poisoned, -1)
        return (
            candidates.token_ids.view(batch, -1),
            scores,
            viable,
            status,
            output_width,
            candidate_width,
        )

    @staticmethod
    def _batch_failure(counts: tuple[int, ...], item_index: int) -> BeamBatchFailure | None:
        for offset, count in enumerate(counts):
            if count == -1:
                return BeamBatchFailure(
                    "beam_device_error",
                    "Invalid numerical value in active Beam row",
                    item_index + offset,
                )
            if count == 0:
                return BeamBatchFailure(
                    "no_valid_beams", "No viable Beam candidates", item_index + offset
                )

        return None

    def _pack_terminal(
        self,
        token_ids: torch.Tensor,
        scores: torch.Tensor,
        viable: torch.Tensor,
        status: torch.Tensor,
        limit: int,
        candidate_width: int,
        options: BeamOutputOptions,
    ) -> torch.Tensor:
        ranked_scores, order = self._rank(scores, viable, limit)
        if (
            _TRITON_AVAILABLE
            and token_ids.device.type == "mlu"
            and candidate_width == 1
            and self._step == 2
            and self._steps == 3
        ):
            from vllm_gr.ops.mlu.beam_sampling import pack_single_child_terminal

            packed = pack_single_child_terminal(
                token_ids,
                ranked_scores,
                order,
                status,
                self._prefixes,
                self._parent_history,
                with_history=options.include_parent_beam_indices,
                with_scores=options.include_cumulative_logprob,
            )
            if packed is not None:
                return packed
        parents = order // candidate_width
        source = parents if self._row_offsets is None else parents + self._row_offsets
        source = source.flatten()
        paths = self._prefixes.index_select(0, source)[:, : self._steps]
        paths[:, self._step] = token_ids.gather(1, order).flatten()
        columns = [status[:, None], paths.reshape(self.batch_size, limit * self._steps)]
        if options.include_parent_beam_indices:
            history = self._parent_history.index_select(0, source)[:, : self._steps]
            history[:, self._step] = parents.flatten()
            columns.append(history.reshape(self.batch_size, limit * self._steps))
        if options.include_cumulative_logprob:
            columns.append(ranked_scores.gather(1, order).view(torch.int32))
        # Status and requested fields share one D2H. Use a bit view to retain
        # all FP32 score bits while keeping token IDs exact.
        return torch.cat(columns, dim=1)

    @staticmethod
    def _rank(
        scores: torch.Tensor, viable: torch.Tensor, width: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = scores.masked_fill(~viable, float("-inf")).flatten(1)
        # Flattening orders equal scores by parent * K + candidate rank.
        order = scores.argsort(dim=1, descending=True, stable=True)[:, :width]
        return scores, order

    def constraint_metadata(self, input_width: int, candidate_width: int) -> ConstraintMetadata:
        batch, width = self.batch_size, self.beam_width
        rows = batch * input_width
        prefixes = self._prefixes.view(batch, width, -1)[
            :, :input_width, :CONSTRAINT_TABLE_MAX_DECODE_STEPS
        ]
        trie_ids = None
        if self._trie_ids is not None:
            trie_ids = self._trie_ids.view(batch, width)[:, :input_width].reshape(rows).contiguous()
        return ConstraintMetadata(
            prefixes.reshape(rows, CONSTRAINT_TABLE_MAX_DECODE_STEPS).contiguous(),
            self._temperature,
            self._step,
            candidate_width,
            trie_ids,
        )

    def _select(
        self,
        token_ids: torch.Tensor,
        scores: torch.Tensor,
        viable: torch.Tensor,
        output_width: int,
        candidate_width: int,
        *,
        use_parent_order: bool = False,
    ) -> None:
        if use_parent_order:
            # Every candidate is viable and already ordered by parent.
            parents = torch.arange(output_width, device=scores.device) // candidate_width
            parents = parents.expand(self.batch_size, -1).reshape(-1)
            tokens = token_ids.flatten()
            selected_scores = scores.flatten()
            active = None
        else:
            scores, order = self._rank(scores, viable, output_width)
            viable = viable.flatten(1)
            if self._step < self._steps - 1:
                ranked_parents = order // candidate_width
                group_key = ranked_parents.float().masked_fill(
                    ~viable.gather(1, order), self.beam_width
                )
                order = order.gather(1, group_key.argsort(dim=1, stable=True))
            active = viable.gather(1, order)
            if output_width < self.beam_width:
                padding = (0, self.beam_width - output_width)
                order = torch.nn.functional.pad(order, padding)
                active = torch.nn.functional.pad(active, padding, value=False)
            active = active.flatten()
            parents = (order // candidate_width).flatten().masked_fill(~active, 0)
            tokens = token_ids.gather(1, order).flatten().masked_fill(~active, 0)
            selected_scores = scores.gather(1, order).flatten()
            if output_width < self.beam_width:
                selected_scores.masked_fill_(~active, float("-inf"))

        source = parents
        if self._row_offsets is not None:
            source = (parents.view(self.batch_size, self.beam_width) + self._row_offsets).flatten()
        prefixes = self._prefixes.index_select(0, source)
        prefixes[:, self._step] = tokens
        history = self._parent_history.index_select(0, source)
        history[:, self._step] = parents

        if active is None:
            self.active_mask.fill_(True)
        else:
            prefixes.masked_fill_(~active[:, None], 0)
            history.masked_fill_(~active[:, None], 0)
            self.active_mask.copy_(active)
        self._prefixes.copy_(prefixes)
        self._parent_history.copy_(history)
        self._scores.copy_(selected_scores)
        self.input_ids.copy_(tokens)
        self.parent_ids.copy_(parents)

    def final_sequences(
        self, options: BeamOutputOptions, *, item_index: int = 0
    ) -> tuple[BeamOutputSequence, ...]:
        """Copy only requested terminal paths, already in global rank order."""
        if self._step != self._steps:
            raise RuntimeError("Beam generation is incomplete")
        count = min(self._active_counts[item_index], options.num_return_sequences)
        start = item_index * self.beam_width
        rows = slice(start, start + count)
        tokens = self._prefixes[rows, : self._steps].cpu().tolist()
        parents = (
            self._parent_history[rows, : self._steps].cpu().tolist()
            if options.include_parent_beam_indices
            else [()] * count
        )
        scores = (
            self._scores[rows].cpu().tolist()
            if options.include_cumulative_logprob
            else [None] * count
        )
        return tuple(
            BeamOutputSequence(tuple(path), score, tuple(parent_path), "length", None)
            for path, score, parent_path in zip(tokens, scores, parents)
        )
