# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Request-local parent KV for incremental Catalog Beam Decode on MLU580."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING

import torch
from vllm_mlu import _mlu_ops

from vllm_gr.config.models import (
    CONSTRAINT_TABLE_MAX_DECODE_STEPS,
    ConstraintMode,
    configured_constraint_mode,
)
from vllm_gr.v1.attention.backends.beam_attn_mlu import (
    MLUGroupedParentKVDecodeContext,
    MLUParentKVDecodeContext,
    MLUSplitPromptPrefix,
    _activate_decode,
    _native_prefix_caches,
    _supports_mlu_short_suffix,
)

from .native_decode import supports_onerec_bf16_decode

if TYPE_CHECKING:
    from collections.abc import Mapping
    from contextlib import AbstractContextManager

    from vllm.config import VllmConfig
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.kv_cache_interface import KVCacheSpec

    from vllm_gr.config import GRConfig
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView

_SUPPORTED_BATCHES = (1, 4, 8)
GROUPED_ONLY_PARENT_KV_WIDTHS = (64, 256, 512)
_SUPPORTED_WIDTHS = (4, 32, 128, *GROUPED_ONLY_PARENT_KV_WIDTHS)
_QWEN3_PARENT_KV_WIDTHS = (128, *GROUPED_ONLY_PARENT_KV_WIDTHS)
_ONEREC_VOCAB_SIZE = 176384
_PAGE_SIZE = 16
_REFERENCE_PROMPT_LENGTH = 1024
_DECODE_STEPS = CONSTRAINT_TABLE_MAX_DECODE_STEPS - 1
_MIN_SPLIT_PROMPT_LENGTH = 2048
_MAX_SPLIT_PROMPT_LENGTH = 8192
_MAX_SPLIT_BEAM_ROWS = 256


def _join_block_ids(chunks: list[torch.Tensor]) -> torch.Tensor | None:
    if not chunks:
        return None
    return (chunks[0] if len(chunks) == 1 else torch.cat(chunks)).long()


def _supports_grouped_prompt_attention(width: int) -> bool:
    return width in _SUPPORTED_WIDTHS and callable(getattr(_mlu_ops, "flash_attention", None))


def supports_compact_onerec_first_decode(execution: BeamBatchExecutionView) -> bool:
    """Only compact BF16 geometries with exact-score and latency evidence."""
    if execution.decode_step != 0:
        return False
    width = execution.beam_width
    schedule = execution.dynamic_beam_widths
    # Smaller GEMM or RMSNorm row counts can change BF16 results. W256/B1's
    # reference-shape projections restore precision at a net latency cost.
    return (width == 512 and schedule == (256, 512, 512) and execution.batch_size in (1, 4, 8)) or (
        width == 256 and schedule == (128, 256, 256) and execution.batch_size in (4, 8)
    )


def supports_qwen3_parent_kv(gr: GRConfig, config: VllmConfig, device: torch.device) -> bool:
    """Check the supported stock Qwen3-0.6B incremental Decode profile."""
    deployment = gr.deployment
    if (
        gr.beam_max_width not in _QWEN3_PARENT_KV_WIDTHS
        or gr.beam_graph_enabled
        or deployment.prefill_graph_enabled
        or deployment.mlu_streaming_head
        or deployment.mlu_split_long_prefix
        or config.cache_config.enable_prefix_caching
        or not _supports_grouped_prompt_attention(gr.beam_max_width)
    ):
        return False

    model = config.model_config
    hf = model.hf_config
    parallel = config.parallel_config
    return (
        config.cache_config.cache_dtype in ("auto", "bfloat16")
        and config.lora_config is None
        and model.dtype == torch.bfloat16
        and model.quantization is None
        and parallel.tensor_parallel_size == parallel.pipeline_parallel_size == 1
        and hf.model_type == "qwen3"
        and hf.vocab_size == 151936
        and (
            hf.hidden_size,
            hf.num_hidden_layers,
            hf.num_attention_heads,
            hf.num_key_value_heads,
            getattr(hf, "head_dim", None),
        )
        == (1024, 28, 16, 8, 128)
        and torch.mlu.get_device_name(device).startswith("MLU580")
    )


def parent_kv_batch_sizes(
    gr: GRConfig, config: VllmConfig, block_size: int | None, device: torch.device
) -> tuple[int, ...]:
    """Admit supported BF16 Eager Catalog Beam deployments."""
    width = gr.beam_max_width
    if width not in _SUPPORTED_WIDTHS or block_size != _PAGE_SIZE:
        return ()
    if (
        gr.beam_max_decode_steps != CONSTRAINT_TABLE_MAX_DECODE_STEPS
        or configured_constraint_mode(gr) is not ConstraintMode.TABLE
        or config.scheduler_config.enable_chunked_prefill
        or not config.model_config.enforce_eager
        or config.model_config.max_model_len <= _DECODE_STEPS
    ):
        return ()

    deployment = gr.deployment
    if width in GROUPED_ONLY_PARENT_KV_WIDTHS:
        # The grouped pool uses native Prompt pages and fixed physical rows.
        # Logical stage widths and candidate K may vary within those rows.
        if not _supports_grouped_prompt_attention(width):
            return ()
    else:
        fixed_widths = (width,) * CONSTRAINT_TABLE_MAX_DECODE_STEPS
        if (
            deployment.beam_width not in (None, fixed_widths)
            or deployment.candidate_width not in (None, fixed_widths)
            or (not deployment.mlu_paged_decode and deployment.beam_batch_sizes != (1,))
            or (
                config.cache_config.enable_prefix_caching
                and not _supports_grouped_prompt_attention(width)
            )
            or not callable(getattr(_mlu_ops, "single_query_cached_kv_attn", None))
        ):
            return ()
    onerec = getattr(config.model_config.hf_config, "vocab_size", None) == _ONEREC_VOCAB_SIZE and (
        supports_onerec_bf16_decode(gr, config, block_size, device, allow_graph=True)
    )
    if not onerec and not supports_qwen3_parent_kv(gr, config, device):
        return ()
    return tuple(batch for batch in deployment.beam_batch_sizes if batch in _SUPPORTED_BATCHES)


@dataclass(frozen=True, slots=True)
class _RequestPages:
    shared: slice
    private: slice
    tail_tokens: int

    @property
    def prompt_blocks(self) -> int:
        return self.shared.stop - self.shared.start + (self.tail_tokens != 0)


@dataclass(frozen=True, slots=True)
class _DecodeGeometry:
    slots: torch.Tensor
    positions: torch.Tensor
    lengths: torch.Tensor
    max_length: int


@dataclass(frozen=True, slots=True)
class _ParentKVGeometry:
    requests: tuple[_RequestPages, ...]
    pages_used: int
    block_tables: torch.Tensor
    request_offsets: torch.Tensor
    query_offsets: torch.Tensor
    stages: tuple[_DecodeGeometry, ...]
    uniform_parent_slots: slice | None


@dataclass(slots=True)
class MLUParentKVSession:
    """Views leased to one owner from its first Decode through its second."""

    geometry: _ParentKVGeometry
    layer_indices: Mapping[str, int]
    pages: torch.Tensor
    gathered_parents: torch.Tensor
    width: int

    def positions(self, depth: int) -> torch.Tensor:
        return self.geometry.stages[depth - 1].positions

    def _inherit(self, parent_ids: torch.Tensor) -> None:
        geometry = self.geometry
        local_rows = parent_ids.view(-1, self.width)
        first = geometry.requests[0]
        if geometry.uniform_parent_slots is not None:
            # A uniform tail layout supports a single gather across the batch.
            slots = self.pages[:, :, geometry.uniform_parent_slots, :, first.tail_tokens]
            global_rows = (local_rows + geometry.request_offsets).flatten().long()
            torch.index_select(slots, 2, global_rows, out=self.gathered_parents)
            slots.copy_(self.gathered_parents)
            return

        local_rows = local_rows.long()
        for layout, parents in zip(geometry.requests, local_rows.unbind(0), strict=True):
            slots = self.pages[:, :, layout.private, :, layout.tail_tokens]
            # Each request uses a different slot or page stride. Reuse
            # contiguous scratch and finish each gather before writing in place.
            scratch = self.gathered_parents.view(-1)[: slots.numel()].view(slots.shape)
            torch.index_select(slots, 2, parents, out=scratch)
            slots.copy_(scratch)

    def decode(
        self, depth: int, parent_ids: torch.Tensor, active_rows: torch.Tensor
    ) -> AbstractContextManager[None]:
        return _activate_decode(self.decode_context(depth, parent_ids, active_rows))

    def decode_context(
        self, depth: int, parent_ids: torch.Tensor, active_rows: torch.Tensor
    ) -> MLUParentKVDecodeContext:
        geometry = self.geometry
        if depth == _DECODE_STEPS:
            self._inherit(parent_ids)
        stage = geometry.stages[depth - 1]
        return MLUParentKVDecodeContext(
            layer_indices=self.layer_indices,
            pages=self.pages,
            block_tables=geometry.block_tables,
            query_offsets=geometry.query_offsets,
            context_lengths=stage.lengths,
            private_slots=stage.slots,
            active_rows=active_rows,
            kv_length=stage.max_length,
        )


@dataclass(slots=True)
class MLUGroupedParentKVSession:
    native_kv: Mapping[str, tuple[torch.Tensor, torch.Tensor]]
    layer_indices: Mapping[str, int]
    suffix_kv: torch.Tensor
    gathered_parents: torch.Tensor
    prefix_tables: torch.Tensor
    prefix_query_offsets: torch.Tensor
    prefix_kv_offsets: torch.Tensor
    query_offsets: torch.Tensor
    prompt_positions: torch.Tensor
    width: int
    max_prompt_length: int
    split_prefix: MLUSplitPromptPrefix | None = None

    def bind_prefix_blocks(self, prompt_blocks: tuple[torch.Tensor, ...]) -> None:
        """Refresh the read-only native page IDs from the current dispatch."""
        for row, block_ids in zip(self.prefix_tables, prompt_blocks, strict=True):
            row[: block_ids.numel()].copy_(block_ids)

    def positions(self, depth: int) -> torch.Tensor:
        return self.prompt_positions + (depth - 1)

    def supports_compact_first_decode(self) -> bool:
        return self.split_prefix is None and _supports_mlu_short_suffix(self.suffix_kv.shape[-1])

    def decode(
        self,
        depth: int,
        parent_ids: torch.Tensor,
        active_rows: torch.Tensor,
        *,
        input_width: int | None = None,
    ) -> AbstractContextManager[None]:
        return _activate_decode(
            self.decode_context(depth, parent_ids, active_rows, input_width=input_width)
        )

    def _reorder_unshared_kv(
        self, beam_index: torch.Tensor, active_rows: torch.Tensor
    ) -> torch.Tensor:
        # Both paths stage the parent's first token before the next forward.
        active_rows = active_rows & (beam_index >= 0) & (beam_index < self.width)
        if _supports_mlu_short_suffix(self.suffix_kv.shape[-1]):
            from vllm_gr.ops.mlu.beam_kv_reorder import select_unshared_kv_fused

            if select_unshared_kv_fused(
                beam_index, active_rows, self.suffix_kv, self.gathered_parents, self.width
            ):
                return active_rows

        first_tokens = self.suffix_kv[:, :, :, 0]
        local = torch.where(active_rows, beam_index, 0).view(-1, self.width)
        global_rows = (local + self.prefix_query_offsets[:-1, None]).flatten().long()
        torch.index_select(first_tokens, 2, global_rows, out=self.gathered_parents)
        first_tokens.copy_(self.gathered_parents)
        return active_rows

    def decode_context(
        self,
        depth: int,
        parent_ids: torch.Tensor,
        active_rows: torch.Tensor,
        *,
        input_width: int | None = None,
    ) -> MLUGroupedParentKVDecodeContext:
        fused = _supports_mlu_short_suffix(self.suffix_kv.shape[-1])
        width = self.width
        query_offsets = self.query_offsets
        prefix_query_offsets = self.prefix_query_offsets
        if input_width is not None:
            if (
                depth != 1
                or not fused
                or self.split_prefix is not None
                or not 0 < input_width < self.width
                or active_rows.numel() != (self.prefix_tables.shape[0] * input_width)
            ):
                raise ValueError("Invalid MLU compact first-step Decode geometry")
            width = input_width
            query_offsets = query_offsets[: active_rows.numel() + 1]
            prefix_query_offsets = query_offsets[::width].contiguous()
        elif depth == _DECODE_STEPS:
            active_rows = self._reorder_unshared_kv(parent_ids, active_rows)
        return MLUGroupedParentKVDecodeContext(
            native_kv=self.native_kv,
            layer_indices=self.layer_indices,
            suffix_kv=self.suffix_kv,
            prefix_tables=self.prefix_tables,
            prefix_query_offsets=prefix_query_offsets,
            prefix_kv_offsets=self.prefix_kv_offsets,
            query_offsets=query_offsets,
            suffix_kv_offsets=(query_offsets if fused or depth == 1 else query_offsets * depth),
            active_rows=active_rows,
            width=width,
            max_prompt_length=self.max_prompt_length,
            depth=depth,
            split_prefix=self.split_prefix,
            suffix_width=self.width if input_width is not None else None,
        )


class MLUParentKVPool:
    """Own shared Prefill pages and private suffix pages in one vendor KV pool."""

    @staticmethod
    def _max_pages_per_request(width: int, max_model_len: int) -> int:
        if width in GROUPED_ONLY_PARENT_KV_WIDTHS:
            # Grouped Decode borrows the native prefix and only stores its private tokens.
            return (width * _DECODE_STEPS + _PAGE_SIZE - 1) // _PAGE_SIZE
        max_prompt = max_model_len - _DECODE_STEPS
        pages = max_prompt // _PAGE_SIZE + width
        # A tail ending one slot before the boundary needs two contiguous
        # private pages for each Beam. Only this remainder can cross in D2.
        if max_prompt >= _PAGE_SIZE - 1:
            crossing_pages = (max_prompt - _PAGE_SIZE + 1) // _PAGE_SIZE + 2 * width
            pages = max(pages, crossing_pages)
        return pages

    @staticmethod
    def estimate_device_bytes(
        specs: Mapping[str, KVCacheSpec],
        batch_sizes: tuple[int, ...],
        *,
        width: int,
        max_model_len: int,
    ) -> int:
        max_batch = max(batch_sizes)
        rows = max_batch * width
        pages = max_batch * MLUParentKVPool._max_pages_per_request(width, max_model_len)
        kv_bytes = sum(spec.page_size_bytes for spec in specs.values())
        max_columns = (max_model_len + _PAGE_SIZE - 1) // _PAGE_SIZE
        if width in GROUPED_ONLY_PARENT_KV_WIDTHS:
            # One live prefix table, two request offsets, row offsets and prompt positions.
            geometry_bytes = (max_batch * (max_columns + 2) + 2 * rows + 3) * 4
        else:
            # Bound the retained reference geometries and one live variable shape.
            geometry_bytes = sum(
                (batch * width * (max_columns + 1 + 3 * _DECODE_STEPS) + 1) * 4
                for batch in (*batch_sizes, max_batch)
            )
        return pages * kv_bytes + rows * (kv_bytes // _PAGE_SIZE) + geometry_bytes

    def __init__(
        self,
        layers: Mapping[str, Attention],
        batch_sizes: tuple[int, ...],
        *,
        width: int,
        max_model_len: int,
        group_prompt_attention: bool = False,
        prefix_caching: bool = False,
        split_long_prefix: bool = False,
        group_w32_prompt_attention: bool = False,
    ) -> None:
        self._native_kv = _native_prefix_caches(layers, width)
        self._group_prompt_attention = (
            group_prompt_attention and _supports_grouped_prompt_attention(width)
        )
        grouped_only = width in GROUPED_ONLY_PARENT_KV_WIDTHS
        self.uses_grouped_prompt_attention = self._group_prompt_attention and (
            prefix_caching or width == 128 or grouped_only
        )
        if grouped_only and not self.uses_grouped_prompt_attention:
            raise ValueError("This MLU parent KV width requires grouped Attention")
        self._layer_indices = {name: index for index, name in enumerate(self._native_kv)}
        sample = next(iter(self._native_kv.values()))[0]
        _, heads, block_size, head_size = sample.shape
        self._split_long_prefix = split_long_prefix and _supports_mlu_short_suffix(head_size)
        self._group_w32_prompt_attention = group_w32_prompt_attention
        if block_size != _PAGE_SIZE:
            raise ValueError("MLU parent KV requires native 16-token pages")
        self._width = width
        self._max_prompt = max_model_len - _DECODE_STEPS
        self._batch_sizes = batch_sizes
        max_batch = max(batch_sizes)
        rows = max_batch * width
        max_pages = max_batch * self._max_pages_per_request(width, max_model_len)
        layer_count = len(self._native_kv)
        self._pages = sample.new_empty((layer_count, 2, max_pages, heads, block_size, head_size))
        self._gather = sample.new_empty((layer_count * 2 * rows * heads * head_size,))
        self._reference_geometries = (
            {
                (_REFERENCE_PROMPT_LENGTH,) * batch: self._make_geometry(
                    (_REFERENCE_PROMPT_LENGTH,) * batch
                )
                for batch in batch_sizes
            }
            if not grouped_only and self._max_prompt >= _REFERENCE_PROMPT_LENGTH
            else {}
        )

    def _make_geometry(self, lengths: tuple[int, ...]) -> _ParentKVGeometry:
        width = self._width
        rows = len(lengths) * width
        tail_geometry = tuple(divmod(length, _PAGE_SIZE) for length in lengths)
        next_private = sum(full for full, _ in tail_geometry)
        width_in_pages = max(
            (length + _DECODE_STEPS + _PAGE_SIZE - 1) // _PAGE_SIZE for length in lengths
        )
        opts = {"device": self._pages.device, "dtype": torch.int32}
        requests = []
        all_tables = []
        all_slots = []
        next_shared = 0
        for full, tail in tail_geometry:
            private_count = (tail + _DECODE_STEPS + _PAGE_SIZE - 1) // _PAGE_SIZE
            private_end = next_private + width * private_count
            shared_end = next_shared + full
            layout = _RequestPages(
                shared=slice(next_shared, shared_end),
                private=slice(next_private, private_end, private_count),
                tail_tokens=tail,
            )
            requests.append(layout)
            shared = torch.arange(next_shared, shared_end, **opts).expand(width, full)
            private = torch.arange(next_private, private_end, **opts).view(width, private_count)
            padding = private[:, -1:].expand(width, width_in_pages - full - private_count)
            all_tables.append(torch.cat((shared, private, padding), dim=1))
            all_slots.append(private[:, 0] * _PAGE_SIZE + tail)
            next_shared = shared_end
            next_private = private_end
        slots = torch.cat(all_slots)
        prompt_lengths = torch.tensor(lengths, **opts).repeat_interleave(width)
        row_offsets = torch.arange(rows + 1, **opts)
        tail = requests[0].tail_tokens
        uniform_private = (
            slice(requests[0].private.start, next_private, requests[0].private.step)
            if all(request.tail_tokens == tail for request in requests)
            else None
        )
        max_prompt = max(lengths)
        return _ParentKVGeometry(
            requests=tuple(requests),
            pages_used=next_private,
            block_tables=torch.cat(all_tables, dim=0),
            request_offsets=row_offsets[:-1].view(len(lengths), width)[:, :1],
            query_offsets=row_offsets,
            stages=tuple(
                _DecodeGeometry(
                    slots + step,
                    prompt_lengths + step,
                    prompt_lengths + step + 1,
                    max_prompt + step + 1,
                )
                for step in range(_DECODE_STEPS)
            ),
            uniform_parent_slots=uniform_private,
        )

    def supports_batch(self, batch: int) -> bool:
        return batch in self._batch_sizes

    def _split_prompt_prefix(
        self, prompt_blocks: tuple[torch.Tensor, ...], lengths: tuple[int, ...]
    ) -> MLUSplitPromptPrefix:
        # Keep both segments nonempty and start the second segment on a native
        # page boundary. The unused tail of the final page is masked by length.
        midpoint = tuple(length // (2 * _PAGE_SIZE) for length in lengths)
        first_lengths = tuple(pages * _PAGE_SIZE for pages in midpoint)
        second_lengths = tuple(
            length - first for length, first in zip(lengths, first_lengths, strict=True)
        )
        split_lengths = first_lengths + second_lengths
        pieces = tuple(row[:mid] for row, mid in zip(prompt_blocks, midpoint, strict=True))
        pieces += tuple(row[mid:] for row, mid in zip(prompt_blocks, midpoint, strict=True))
        opts = {"device": self._pages.device, "dtype": torch.int32}
        tables = torch.zeros((len(pieces), max(piece.numel() for piece in pieces)), **opts)
        for table, piece in zip(tables, pieces, strict=True):
            table[: piece.numel()].copy_(piece)
        return MLUSplitPromptPrefix(
            block_tables=tables,
            query_offsets=torch.arange(0, len(pieces) * self._width + 1, self._width, **opts),
            kv_offsets=torch.tensor((0, *accumulate(split_lengths)), **opts),
            max_length=max(split_lengths),
        )

    def _begin_grouped(
        self,
        prompt_blocks: tuple[torch.Tensor, ...],
        lengths: tuple[int, ...],
        *,
        split: bool = False,
    ) -> MLUGroupedParentKVSession:
        rows = len(lengths) * self._width
        opts = {"device": self._pages.device, "dtype": torch.int32}
        max_prompt = max(lengths)
        max_blocks = (max_prompt + _PAGE_SIZE - 1) // _PAGE_SIZE
        prefix_tables = torch.zeros((len(lengths), max_blocks), **opts)
        for row, (block_ids, length) in enumerate(zip(prompt_blocks, lengths, strict=True)):
            count = (length + _PAGE_SIZE - 1) // _PAGE_SIZE
            if block_ids.numel() != count:
                raise RuntimeError("MLU grouped parent KV Decode needs every native Prefill page")
            prefix_tables[row, :count].copy_(block_ids)

        # The native Prompt pages are read-only during Decode. Reuse the existing
        # workspace and parent gather buffer for just the two private tokens.
        layers, _, _, heads, _, dim = self._pages.shape
        suffix_size = layers * 2 * rows * _DECODE_STEPS * heads * dim
        suffix = self._pages.view(-1)[:suffix_size].view(layers, 2, rows, _DECODE_STEPS, heads, dim)
        gathered = self._gather[: suffix_size // _DECODE_STEPS].view(layers, 2, rows, heads, dim)
        return MLUGroupedParentKVSession(
            native_kv=self._native_kv,
            layer_indices=self._layer_indices,
            suffix_kv=suffix,
            gathered_parents=gathered,
            prefix_tables=prefix_tables,
            prefix_query_offsets=torch.arange(0, rows + 1, self._width, **opts),
            prefix_kv_offsets=torch.tensor((0, *accumulate(lengths)), **opts),
            query_offsets=torch.arange(rows + 1, **opts),
            prompt_positions=torch.tensor(lengths, **opts).repeat_interleave(self._width),
            width=self._width,
            max_prompt_length=max_prompt,
            split_prefix=self._split_prompt_prefix(prompt_blocks, lengths) if split else None,
        )

    def begin(
        self, prompt_blocks: tuple[torch.Tensor, ...], lengths: tuple[int, ...]
    ) -> MLUParentKVSession | MLUGroupedParentKVSession:
        if (
            not self.supports_batch(len(lengths))
            or len(prompt_blocks) != len(lengths)
            or any(not 0 < length <= self._max_prompt for length in lengths)
        ):
            raise ValueError("MLU parent KV Decode received invalid prompt geometry")
        split = (
            self._split_long_prefix
            and len(lengths) * self._width <= _MAX_SPLIT_BEAM_ROWS
            and _MIN_SPLIT_PROMPT_LENGTH <= min(lengths)
            and max(lengths) <= _MAX_SPLIT_PROMPT_LENGTH
        )
        # Narrow B1 stays on single-query Attention unless it requests
        # an eligible split. W32 grouping opts into different BF16 geometry.
        grouped_narrow = len(lengths) >= 4 and (
            (self._width == 4 and min(lengths) >= 4 * _PAGE_SIZE)
            or (self._width == 32 and self._group_w32_prompt_attention)
        )
        if (
            self.uses_grouped_prompt_attention
            or self._group_prompt_attention
            and (split or grouped_narrow)
        ):
            return self._begin_grouped(prompt_blocks, lengths, split=split)
        geometry = self._reference_geometries.get(lengths)
        if geometry is None:
            geometry = self._make_geometry(lengths)
        pages = self._pages[:, :, : geometry.pages_used]
        first_pool = pages[:, :, geometry.requests[0].private, :, 0]
        scratch_shape = (*first_pool.shape[:2], len(lengths) * self._width, *first_pool.shape[3:])
        scratch_size = first_pool.numel() * len(lengths)
        gathered = self._gather[:scratch_size].view(scratch_shape)
        full_blocks = []
        tail_blocks = []
        tail_layouts = []
        for layout, block_ids in zip(geometry.requests, prompt_blocks, strict=True):
            if block_ids.numel() != layout.prompt_blocks:
                raise RuntimeError("MLU parent KV Decode needs every native Prefill page")
            full_count = layout.shared.stop - layout.shared.start
            if full_count:
                full_blocks.append(block_ids[:full_count])
            if layout.tail_tokens:
                tail_blocks.append(block_ids[-1:])
                tail_layouts.append(layout)

        # Geometry stores complete pages contiguously in request order.
        shared_ids = _join_block_ids(full_blocks)
        tail_ids = _join_block_ids(tail_blocks)
        shared_count = geometry.requests[-1].shared.stop
        for name, kv in self._native_kv.items():
            layer = pages[self._layer_indices[name]]
            for source, destination in zip(kv, layer.unbind(0), strict=True):
                if shared_ids is not None:
                    torch.index_select(source, 0, shared_ids, out=destination[:shared_count])
                if tail_ids is not None:
                    tail_pages = source.index_select(0, tail_ids)
                    # Each Beam retains a writable copy for its two Decode steps.
                    for index, layout in enumerate(tail_layouts):
                        tail = tail_pages[index : index + 1, :, : layout.tail_tokens]
                        destination[layout.private, :, : layout.tail_tokens].copy_(tail)
        return MLUParentKVSession(geometry, self._layer_indices, pages, gathered, self._width)
