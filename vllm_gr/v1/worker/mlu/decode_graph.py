# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Own the model-forward graphs for one Cambricon GR Decode runner."""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from vllm.forward_context import get_forward_context
from vllm_mlu.compilation.mlu_graph import preserve_pinned_memory

from vllm_gr.v1.attention.backends.beam_attn_mlu import (
    _ACTIVE_DECODE,
    MLUGroupedParentKVDecodeContext,
    MLUParentKVDecodeContext,
    _activate_decode,
    _PackedSuffixContext,
    _PagedSuffixContext,
    _RaggedPackedSuffixContext,
)

from .prefill_graph import MLUBeamPrefillGraph

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

_MAX_PROMPT_LENGTHS = 4
# Four different prompt lengths can each have a full and a remainder wave
# at both suffix depths. Keep one warmed batch resident across requests.
_MAX_SCORING_SHAPES = 16
_MAX_PARENT_KV_SHAPES = 8

_ParentKVFrame = MLUParentKVDecodeContext | MLUGroupedParentKVDecodeContext


@dataclass(slots=True)
class _DecodeReplay:
    graph: torch.mlu.MLUGraph
    input_ids: torch.Tensor
    positions: torch.Tensor
    prompt_blocks: torch.Tensor
    active_rows: torch.Tensor
    hidden: torch.Tensor


@dataclass(slots=True)
class _ScoringReplay:
    graph: torch.mlu.MLUGraph
    input_ids: torch.Tensor
    positions: torch.Tensor
    hidden: torch.Tensor
    forward: Callable[..., torch.Tensor]
    # In paged scoring these bindings include per-shape block and offset
    # tensors that would otherwise be released when the capture scope exits.
    bindings: _PagedSuffixContext | _PackedSuffixContext | _RaggedPackedSuffixContext


@dataclass(slots=True)
class _ParentKVReplay:
    graph: torch.mlu.MLUGraph
    input_ids: torch.Tensor
    positions: torch.Tensor
    frame: _ParentKVFrame
    hidden: torch.Tensor
    forward: Callable[..., torch.Tensor]


def _tensor_layout(tensor: torch.Tensor) -> tuple:
    return (tensor.shape, tensor.stride(), tensor.dtype, tensor.device)


def _parent_kv_bindings(frame: _ParentKVFrame) -> tuple[tuple, dict[str, torch.Tensor]]:
    # Graphs borrow the KV payload from the runner's pool. All other tensors
    # are rebound to owned staging so request and Decode metadata may change.
    bindings = {"active_rows": frame.active_rows, "query_offsets": frame.query_offsets}
    if isinstance(frame, MLUGroupedParentKVDecodeContext):
        bindings.update(
            prefix_tables=frame.prefix_tables,
            prefix_query_offsets=frame.prefix_query_offsets,
            prefix_kv_offsets=frame.prefix_kv_offsets,
            suffix_kv_offsets=frame.suffix_kv_offsets,
        )
        if frame.parent_ids is not None:
            bindings["parent_ids"] = frame.parent_ids
        pool = frame.suffix_kv
        geometry = (id(frame.native_kv), frame.width, frame.max_prompt_length)
    else:
        bindings.update(
            block_tables=frame.block_tables,
            context_lengths=frame.context_lengths,
            private_slots=frame.private_slots,
        )
        pool = frame.pages
        geometry = (frame.kv_length,)
    layout = (
        type(frame),
        id(frame.layer_indices),
        pool.data_ptr(),
        _tensor_layout(pool),
        geometry,
        tuple((name, _tensor_layout(value)) for name, value in bindings.items()),
    )
    return layout, bindings


def _scoring_layout(
    frame: _PagedSuffixContext | _PackedSuffixContext | _RaggedPackedSuffixContext,
) -> tuple:
    if isinstance(frame, _PagedSuffixContext):
        # Layout is derived solely from the pool maps and this geometry.
        # The first call's tensors are kept alive by _ScoringReplay.
        return (type(frame), id(frame.layers), frame.slots, frame.kv_length, frame.requests)

    storage = (
        id(frame.prefixes),
        frame.staging.data_ptr(),
        frame.query_offsets.data_ptr(),
        frame.kv_offsets.data_ptr(),
    )
    if isinstance(frame, _PackedSuffixContext):
        return (
            type(frame),
            storage,
            frame.prompt_length,
            frame.suffix_length,
            frame.requests,
            frame.query_tile.data_ptr() if frame.query_tile is not None else None,
        )
    return (
        type(frame),
        storage,
        frame.prompt_groups,
        frame.suffix_length,
        frame.active_rows.data_ptr(),
        frame.query_tile.data_ptr() if frame.query_tile is not None else None,
    )


class MLUBeamDecodeGraph:
    """Cache Decode graphs for a bounded set of exact prompt and scorer shapes."""

    def __init__(
        self,
        device: torch.device,
        forward: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor, int], torch.Tensor
        ],
    ) -> None:
        self._device = device
        self._forward = forward
        self._capture_stream = torch.mlu.Stream(device=device)
        self._entries: OrderedDict[int, dict[int, _DecodeReplay]] = OrderedDict()
        self._scoring: OrderedDict[tuple, _ScoringReplay] = OrderedDict()
        self._parent_kv: OrderedDict[tuple, _ParentKVReplay] = OrderedDict()
        self._parent_kv_captures = Counter[int]()
        self._parent_kv_replays = Counter[int]()
        self._pending_scoring: OrderedDict[tuple, Hashable] = OrderedDict()
        self._native_scoring: MLUBeamPrefillGraph | None = None
        self._replayed: Counter[tuple[int, int]] = Counter()
        self._fallback: Counter[str] = Counter()
        self._scoring_captures = 0
        self._scoring_replays = 0
        self._captures = 0
        self._evictions = 0
        self._replays = 0

    def run(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        prompt_blocks: torch.Tensor,
        prompt_length: int,
        active_rows: torch.Tensor,
        suffix_length: int,
    ) -> torch.Tensor:
        by_suffix = self._entries.get(prompt_length)
        if by_suffix is None:
            if len(self._entries) == _MAX_PROMPT_LENGTHS:
                torch.mlu.current_stream(self._device).synchronize()
                self._release(next(iter(self._entries)))
                self._evictions += 1
            by_suffix = self._entries[prompt_length] = {}
        self._entries.move_to_end(prompt_length)
        entry = by_suffix.get(suffix_length)
        if entry is None:
            # Warm the native kernels first. Both calls write the same current
            # suffix slot and leave the prior suffix and native KV pages intact.
            self._forward(
                input_ids, positions, prompt_blocks, prompt_length, active_rows, suffix_length
            )
            graph = torch.mlu.MLUGraph()
            static_ids = input_ids.clone()
            static_positions = positions.clone()
            static_blocks = prompt_blocks.clone()
            static_active_rows = active_rows.clone()
            with preserve_pinned_memory(), torch.mlu.graph(graph, stream=self._capture_stream):
                hidden = self._forward(
                    static_ids,
                    static_positions,
                    static_blocks,
                    prompt_length,
                    static_active_rows,
                    suffix_length,
                )
            entry = by_suffix[suffix_length] = _DecodeReplay(
                graph, static_ids, static_positions, static_blocks, static_active_rows, hidden
            )
            self._captures += 1
        else:
            entry.input_ids.copy_(input_ids)
            # Position is a function of the exact prompt length and suffix key.
            entry.prompt_blocks.copy_(prompt_blocks)
            entry.active_rows.copy_(active_rows)
        entry.graph.replay()
        self._replayed[prompt_length, suffix_length] += 1
        self._replays += 1
        return entry.hidden

    def run_scoring(
        self,
        key: Hashable,
        forward: Callable[..., torch.Tensor],
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        generation: Hashable | None = None,
    ) -> torch.Tensor:
        """Capture the suffix model forward after eager native prefix seeding.

        The caller enters the packed or paged suffix context on every call so
        mutable pool offsets and masks are updated. Once the cache fills,
        a new variant must recur in another request before evicting a graph.
        """
        frame = _ACTIVE_DECODE.get()
        if (
            not isinstance(
                frame, (_PagedSuffixContext, _PackedSuffixContext, _RaggedPackedSuffixContext)
            )
            or get_forward_context().attn_metadata is not None
        ):
            self._fallback["scoring_layout"] += 1
            return forward(input_ids=input_ids, positions=positions)
        signature = (
            key,
            id(forward),
            _scoring_layout(frame),
            input_ids.shape,
            input_ids.stride(),
            input_ids.dtype,
            positions.shape,
            positions.stride(),
            positions.dtype,
        )
        entry = self._scoring.get(signature)
        if entry is None:
            if (
                len(self._scoring) == _MAX_SCORING_SHAPES
                and generation is not None
                and self._pending_scoring.get(signature, generation) == generation
            ):
                self._pending_scoring[signature] = generation
                if len(self._pending_scoring) > 2 * _MAX_SCORING_SHAPES:
                    self._pending_scoring.popitem(last=False)
                self._fallback["scoring_variant_warmup"] += 1
                return forward(input_ids=input_ids, positions=positions)
            self._pending_scoring.pop(signature, None)
            if len(self._scoring) == _MAX_SCORING_SHAPES:
                torch.mlu.current_stream(self._device).synchronize()
                _, victim = self._scoring.popitem(last=False)
                victim.graph.reset()
                self._evictions += 1
            forward(input_ids=input_ids, positions=positions)
            graph = torch.mlu.MLUGraph()
            static_ids = input_ids.clone()
            static_positions = positions.clone()
            with preserve_pinned_memory(), torch.mlu.graph(graph, stream=self._capture_stream):
                hidden = forward(input_ids=static_ids, positions=static_positions)
            entry = self._scoring[signature] = _ScoringReplay(
                graph, static_ids, static_positions, hidden, forward, frame
            )
            self._captures += 1
            self._scoring_captures += 1
        else:
            entry.input_ids.copy_(input_ids)
            entry.positions.copy_(positions)
            self._scoring.move_to_end(signature)
        entry.graph.replay()
        self._replays += 1
        self._scoring_replays += 1
        return entry.hidden

    def run_parent_kv(
        self,
        forward: Callable[..., torch.Tensor],
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        frame: _ParentKVFrame,
        depth: int,
    ) -> torch.Tensor:
        """Replay the model forward after eager page preparation and inheritance."""
        layout, bindings = _parent_kv_bindings(frame)
        signature = (
            id(forward),
            depth,
            layout,
            _tensor_layout(input_ids),
            _tensor_layout(positions),
        )
        entry = self._parent_kv.get(signature)
        if entry is None:
            stream = torch.mlu.current_stream(self._device)
            if len(self._parent_kv) == _MAX_PARENT_KV_SHAPES:
                stream.synchronize()
                _, victim = self._parent_kv.popitem(last=False)
                victim.graph.reset()
                self._evictions += 1
            # These forwards only write the current private slot. Prompt KV
            # and the first suffix slot used by Decode 2 remain untouched.
            with _activate_decode(frame):
                forward(input_ids=input_ids, positions=positions)
            static_ids = input_ids.clone()
            static_positions = positions.clone()
            static_frame = replace(
                frame, **{name: value.clone() for name, value in bindings.items()}
            )
            graph = torch.mlu.MLUGraph()
            self._capture_stream.wait_stream(stream)
            with (
                preserve_pinned_memory(),
                torch.mlu.graph(graph, stream=self._capture_stream),
                _activate_decode(static_frame),
            ):
                hidden = forward(input_ids=static_ids, positions=static_positions)
            stream.wait_stream(self._capture_stream)
            entry = self._parent_kv[signature] = _ParentKVReplay(
                graph, static_ids, static_positions, static_frame, hidden, forward
            )
            self._captures += 1
            self._parent_kv_captures[depth] += 1
        else:
            entry.input_ids.copy_(input_ids)
            entry.positions.copy_(positions)
            for name, value in bindings.items():
                getattr(entry.frame, name).copy_(value)
            self._parent_kv.move_to_end(signature)
        entry.graph.replay()
        self._replays += 1
        self._parent_kv_replays[depth] += 1
        return entry.hidden

    def run_native_scoring(
        self,
        forward: Callable[..., torch.Tensor],
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Capture one exact native score forward with the caller's scratch KV."""
        if _ACTIVE_DECODE.get() is not None:
            return forward(input_ids=input_ids, positions=positions)
        if self._native_scoring is None:
            self._native_scoring = MLUBeamPrefillGraph(self._device, native_scoring=True)
        return self._native_scoring._run(forward, {"input_ids": input_ids, "positions": positions})

    def status(self) -> dict:
        return {
            "captured": {
                str(length): sorted(by_suffix)
                for length, by_suffix in sorted(self._entries.items())
            },
            "replayed": {f"{length}:{suffix}": n for (length, suffix), n in self._replayed.items()},
            "captures": self._captures,
            "evictions": self._evictions,
            "replays": self._replays,
            "fallback": dict(self._fallback),
            "scoring": {
                "entries": len(self._scoring),
                "captures": self._scoring_captures,
                "replays": self._scoring_replays,
            },
            "parent_kv": {
                "entries": len(self._parent_kv),
                "captures_by_depth": {str(k): v for k, v in self._parent_kv_captures.items()},
                "replays_by_depth": {str(k): v for k, v in self._parent_kv_replays.items()},
            },
            "native_scoring": (
                self._native_scoring.status() if self._native_scoring is not None else {}
            ),
        }

    def _release(self, prompt_length: int) -> None:
        for entry in self._entries.pop(prompt_length).values():
            entry.graph.reset()
        # Keep the telemetry bounded with the same lifetime as its graphs.
        for suffix in (1, 2):
            self._replayed.pop((prompt_length, suffix), None)

    def close(self) -> None:
        self._pending_scoring.clear()
        if self._native_scoring is not None:
            self._native_scoring.close()
        if self._entries or self._scoring or self._parent_kv:
            torch.mlu.current_stream(self._device).synchronize()
        for length in tuple(self._entries):
            self._release(length)
        for entry in self._scoring.values():
            entry.graph.reset()
        self._scoring.clear()
        for entry in self._parent_kv.values():
            entry.graph.reset()
        self._parent_kv.clear()
