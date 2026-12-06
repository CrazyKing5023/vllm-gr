# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Beam attention over a shared paged prefix and private suffix KV."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from importlib.util import find_spec
from typing import TYPE_CHECKING

import torch
from vllm_mlu import _mlu_ops
from vllm_mlu.v1.attention.backends.tmo_flash_attn import (
    TMOFlashAttentionBackend,
    TMOFlashAttentionImpl,
)

from vllm_gr.config.models import CONSTRAINT_TABLE_MAX_DECODE_STEPS

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.kv_cache_interface import KVCacheSpec

# Prefill scores the first token before a private suffix is present.
_MAX_SUFFIX_LENGTH = CONSTRAINT_TABLE_MAX_DECODE_STEPS - 1
_PRIVATE_TAIL_PROMPT_LENGTH = 32
_MAX_PRIVATE_TAIL_LENGTH = _PRIVATE_TAIL_PROMPT_LENGTH + _MAX_SUFFIX_LENGTH
_PRIVATE_PAGES_PER_BEAM = 2


@cache
def _has_mlu_triton() -> bool:
    if find_spec("triton") is None:
        return False
    from triton.backends import backends

    return "mlu" in backends


def _supports_mlu_short_suffix(head_size: int) -> bool:
    return head_size == 128 and _has_mlu_triton()


@dataclass
class _LayerKV:
    paged_key: torch.Tensor
    paged_value: torch.Tensor
    suffix: torch.Tensor


@dataclass(frozen=True)
class _DecodeContext:
    layers: Mapping[str, _LayerKV]
    block_tables: torch.Tensor
    prompt_length: int
    active_rows: torch.Tensor
    suffix_length: int
    query_offsets: torch.Tensor
    prefix_offsets: torch.Tensor
    suffix_offsets: torch.Tensor


@dataclass(frozen=True)
class _PagedLayerKV:
    key_cache: torch.Tensor
    value_cache: torch.Tensor
    private: torch.Tensor


@dataclass(frozen=True)
class _PagedDecodeContext:
    layers: Mapping[str, _PagedLayerKV]
    block_tables: torch.Tensor
    active_rows: torch.Tensor
    query_offsets: torch.Tensor
    kv_offsets: torch.Tensor
    kv_length: int
    private_page: int
    private_offset: int


@dataclass(frozen=True)
class MLUParentKVDecodeContext:
    layer_indices: Mapping[str, int]
    pages: torch.Tensor
    block_tables: torch.Tensor
    query_offsets: torch.Tensor
    context_lengths: torch.Tensor
    private_slots: torch.Tensor
    active_rows: torch.Tensor
    kv_length: int


@dataclass(frozen=True, slots=True)
class MLUSplitPromptPrefix:
    block_tables: torch.Tensor
    query_offsets: torch.Tensor
    kv_offsets: torch.Tensor
    max_length: int


@dataclass(frozen=True, slots=True)
class MLUGroupedParentKVDecodeContext:
    native_kv: Mapping[str, tuple[torch.Tensor, torch.Tensor]]
    layer_indices: Mapping[str, int]
    suffix_kv: torch.Tensor
    prefix_tables: torch.Tensor
    prefix_query_offsets: torch.Tensor
    prefix_kv_offsets: torch.Tensor
    query_offsets: torch.Tensor
    suffix_kv_offsets: torch.Tensor
    active_rows: torch.Tensor
    width: int
    max_prompt_length: int
    depth: int
    parent_ids: torch.Tensor | None = None
    split_prefix: MLUSplitPromptPrefix | None = None


@dataclass(frozen=True)
class _PagedSuffixContext:
    layers: Mapping[str, _PagedLayerKV]
    block_tables: torch.Tensor
    query_offsets: torch.Tensor
    kv_offsets: torch.Tensor
    slots: tuple[tuple[int, int], ...]
    kv_length: int
    requests: int


@dataclass(frozen=True)
class _PackedSuffixContext:
    prefixes: Mapping[str, torch.Tensor]
    staging: torch.Tensor
    query_offsets: torch.Tensor
    kv_offsets: torch.Tensor
    prompt_length: int
    suffix_length: int
    requests: int
    query_tile: torch.Tensor | None

    @property
    def kv_length(self) -> int:
        return self.prompt_length + self.suffix_length


@dataclass(frozen=True)
class _LongPagedTailContext:
    layer_indices: Mapping[str, int]
    pages: torch.Tensor
    block_tables: torch.Tensor
    private_slots: torch.Tensor
    query_offsets: torch.Tensor
    kv_offsets: torch.Tensor
    prompt_length: int
    suffix_length: int
    requests: int
    query_tile: torch.Tensor
    prefix_queries: Mapping[str, torch.Tensor]

    @property
    def kv_length(self) -> int:
        return self.prompt_length + self.suffix_length


@dataclass(frozen=True)
class _RaggedPackedSuffixContext:
    prefixes: Mapping[str, torch.Tensor]
    staging: torch.Tensor
    query_offsets: torch.Tensor
    kv_offsets: torch.Tensor
    active_rows: torch.Tensor
    prompt_groups: tuple[tuple[int, int, int], ...]
    suffix_length: int
    query_tile: torch.Tensor | None

    @property
    def requests(self) -> int:
        return self.active_rows.numel()

    @property
    def kv_length(self) -> int:
        return max(length for _, length, _ in self.prompt_groups) + self.suffix_length


_DecodeFrame = (
    _DecodeContext
    | _PagedDecodeContext
    | MLUParentKVDecodeContext
    | MLUGroupedParentKVDecodeContext
    | _PagedSuffixContext
    | _PackedSuffixContext
    | _LongPagedTailContext
    | _RaggedPackedSuffixContext
)
_ACTIVE_DECODE: ContextVar[_DecodeFrame | None] = ContextVar("mlu_gr_decode", default=None)
_CAPTURE_REFERENCE_PREFIX: ContextVar[
    Callable[[str, torch.Tensor, torch.Tensor | None, torch.Tensor | None], None] | None
] = ContextVar("mlu_gr_reference_prefix", default=None)


@contextmanager
def _activate_decode(context: _DecodeFrame) -> Iterator[None]:
    if _ACTIVE_DECODE.get() is not None:
        raise RuntimeError("MLU Beam attention does not support nested Decode forwards")
    token = _ACTIVE_DECODE.set(context)
    try:
        yield
    finally:
        _ACTIVE_DECODE.reset(token)


@contextmanager
def _capture_reference_prefix(
    layers: Mapping[str, object],
    prompt_length: int,
    write: Callable[[str, torch.Tensor, torch.Tensor], None],
    *,
    prefix_queries: Mapping[str, torch.Tensor] | None = None,
) -> Iterator[None]:
    if _CAPTURE_REFERENCE_PREFIX.get() is not None or _ACTIVE_DECODE.get() is not None:
        raise RuntimeError("MLU Beam reference capture requires a dedicated cold forward")
    remaining = set(layers)

    def capture(
        name: str, query: torch.Tensor, key: torch.Tensor | None, value: torch.Tensor | None
    ) -> None:
        if (
            name not in remaining
            or key is None
            or value is None
            or key.ndim != 3
            or value.shape != key.shape
            or key.shape[0] < prompt_length
            or key.dtype != torch.bfloat16
            or value.dtype != torch.bfloat16
        ):
            raise RuntimeError("MLU Beam reference capture requires raw BF16 KV on each layer")
        if prefix_queries is not None:
            target = prefix_queries[name][:prompt_length]
            source = query[prompt_length - target.shape[0] : prompt_length]
            if source.shape != target.shape or source.dtype != target.dtype:
                raise RuntimeError("MLU Beam reference capture requires raw BF16 queries")
            target.copy_(source)
        write(name, key[:prompt_length], value[:prompt_length])
        remaining.remove(name)

    token = _CAPTURE_REFERENCE_PREFIX.set(capture)
    try:
        yield
        if remaining:
            raise RuntimeError("MLU Beam reference seed did not visit every attention layer")
    finally:
        _CAPTURE_REFERENCE_PREFIX.reset(token)


def _native_prefix_caches(
    layers: Mapping[str, Attention], width: int
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    if not layers or width < 1:
        raise ValueError("MLU Beam KV requires attention layers and a positive width")
    caches = {}
    for name, layer in layers.items():
        impl = layer.impl
        if not isinstance(impl, MLUBeamAttentionImpl):
            raise RuntimeError(f"MLU Beam attention was not selected for layer {name}")  # noqa: TRY004
        caches[name] = impl.get_beam_prefix_cache(layer)
    first_key = next(iter(caches.values()))[0]
    if any(
        key.device != first_key.device or key.shape[1:] != first_key.shape[1:]
        for key, _ in caches.values()
    ):
        raise ValueError("MLU Beam attention layers must share the device and KV geometry")
    return caches


def _check_active_rows(active_rows: torch.Tensor, width: int, device: torch.device) -> None:
    if (
        active_rows.shape != (width,)
        or active_rows.device != device
        or active_rows.dtype != torch.bool
    ):
        raise ValueError("MLU Beam attention requires a device bool mask for its physical rows")


def _check_prompt_blocks(
    block_ids: torch.Tensor, prompt_length: int, block_size: int, device: torch.device
) -> int:
    num_blocks = (prompt_length + block_size - 1) // block_size
    if (
        prompt_length < 1
        or block_ids.ndim != 1
        or block_ids.device != device
        or block_ids.dtype != torch.int32
        or block_ids.numel() < num_blocks
    ):
        raise ValueError("MLU Beam attention requires the device int32 prompt block IDs")
    return num_blocks


def _safe_parents(
    parent_indices: torch.Tensor, active_rows: torch.Tensor, width: int, device: torch.device
) -> torch.Tensor:
    _check_active_rows(active_rows, width, device)
    if (
        parent_indices.shape != (width,)
        or parent_indices.device != device
        or parent_indices.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("MLU Beam attention requires device integer parent indices")
    return torch.where(active_rows, parent_indices, 0)


def _ragged_offsets(
    lengths: tuple[int, ...], widths: tuple[int, ...], device: torch.device
) -> torch.Tensor:
    offsets = [0]
    for length, width in zip(lengths, widths, strict=True):
        start = offsets[-1]
        offsets.extend(start + step * length for step in range(1, width + 1))
    return torch.tensor(offsets, dtype=torch.int32, device=device)


def _copy_packed_prefix(
    pages: torch.Tensor, prefix: torch.Tensor, full_pages: int, partial_tokens: int
) -> None:
    block_size = pages.size(2)
    full_tokens = full_pages * block_size
    if full_pages:
        prefix[:full_tokens].unflatten(0, (full_pages, block_size)).copy_(
            pages[:full_pages].transpose(1, 2)
        )
    if partial_tokens:
        prefix[full_tokens : full_tokens + partial_tokens].copy_(
            pages[full_pages, :, :partial_tokens].transpose(0, 1)
        )


class MLUBeamKVPool:
    """One eager Beam group's private KV across all native attention layers."""

    def __init__(self, layers: Mapping[str, Attention], width: int) -> None:
        self._width = width
        caches = _native_prefix_caches(layers, width)
        first_key = next(iter(caches.values()))[0]
        self._device = first_key.device
        _, kv_heads, self._block_size, head_size = first_key.shape
        # One allocation per pool lets one gather and one clear cover all layers.
        self._suffix = first_key.new_zeros(
            (len(caches), 2, width, _MAX_SUFFIX_LENGTH, kv_heads, head_size)
        )
        self._reorder_buffer = torch.empty_like(self._suffix)
        self._layers = {
            name: _LayerKV(paged_key, paged_value, suffix)
            for (name, (paged_key, paged_value)), suffix in zip(
                caches.items(), self._suffix.unbind(0), strict=True
            )
        }
        self._query_offsets = torch.arange(width + 1, dtype=torch.int32, device=self._device)

    @property
    def device_bytes(self) -> int:
        """Persistent device bytes owned by the pool, excluding shared prompt pages."""
        return self._query_offsets.nbytes + self._suffix.nbytes + self._reorder_buffer.nbytes

    def decode(
        self,
        block_ids: torch.Tensor,
        prompt_length: int,
        active_rows: torch.Tensor,
        suffix_length: int,
    ) -> AbstractContextManager[None]:
        """Route one synchronous eager model forward through private suffix attention."""
        _check_active_rows(active_rows, self._width, self._device)
        if prompt_length < 1 or not 1 <= suffix_length <= _MAX_SUFFIX_LENGTH:
            raise ValueError(
                "MLU Beam attention requires a nonempty prompt and one or two suffix tokens"
            )
        num_prompt_blocks = _check_prompt_blocks(
            block_ids, prompt_length, self._block_size, self._device
        )
        block_tables = block_ids[:num_prompt_blocks].expand(self._width, -1).contiguous()
        return _activate_decode(
            _DecodeContext(
                self._layers,
                block_tables,
                prompt_length,
                active_rows,
                suffix_length,
                self._query_offsets,
                self._query_offsets * prompt_length,
                self._query_offsets * suffix_length,
            )
        )

    def reorder(self, parent_indices: torch.Tensor, active_rows: torch.Tensor) -> None:
        """Gather private KV from selected parents before writing the next token."""
        safe_parents = _safe_parents(parent_indices, active_rows, self._width, self._device)
        inactive = ~active_rows[None, None, :, None, None, None]
        torch.index_select(self._suffix, 2, safe_parents, out=self._reorder_buffer)
        self._reorder_buffer.masked_fill_(inactive, 0)
        self._suffix.copy_(self._reorder_buffer)

    def reset(self) -> None:
        """Clear the suffix at a request boundary."""
        self._suffix.zero_()


class MLUPagedBeamKVPool:
    """One native-format KV workspace for paged Beam Decode.

    A complete prompt page occupies one workspace page shared by all beams.
    Each beam owns two consecutive tail pages in the same address space.
    """

    @staticmethod
    def estimate_device_bytes(
        specs: Mapping[str, KVCacheSpec],
        width: int,
        max_prompt_length: int,
        *,
        retain_suffix: bool = True,
    ) -> int:
        """Reserve workspace from the native KV budget before allocating either cache."""
        block_size = next(iter(specs.values())).block_size
        prefix_pages = max_prompt_length // block_size
        tail_pages = width * _PRIVATE_PAGES_PER_BEAM
        # Retained suffixes need a second copy for duplicate-safe gather.
        layers = (prefix_pages + (2 if retain_suffix else 1) * tail_pages) * sum(
            spec.page_size_bytes for spec in specs.values()
        )
        metadata = (width + 1 + prefix_pages + tail_pages) * torch.int32.itemsize
        return layers + metadata

    def __init__(
        self,
        layers: Mapping[str, Attention],
        width: int,
        *,
        max_prompt_length: int,
        retain_suffix: bool = True,
    ) -> None:
        if max_prompt_length < 1:
            raise ValueError("MLU paged Beam KV requires a positive prompt capacity")
        self._width = width
        self._max_prompt_length = max_prompt_length
        self._prompt_length: int | None = None
        self._native_caches = _native_prefix_caches(layers, width)
        first_key = next(iter(self._native_caches.values()))[0]
        self._device = first_key.device
        _, kv_heads, self._block_size, head_size = first_key.shape
        prefix_pages = max_prompt_length // self._block_size
        private_pages = width * _PRIVATE_PAGES_PER_BEAM
        self._pages = first_key.new_empty(
            (
                len(layers),
                2,
                prefix_pages + private_pages,
                kv_heads,
                self._block_size,
                head_size,
            )
        )
        self._tail = self._pages[:, :, prefix_pages:].unflatten(2, (width, _PRIVATE_PAGES_PER_BEAM))
        self._reorder_buffer = None
        if retain_suffix:
            self._tail.zero_()
            self._reorder_buffer = torch.empty_like(
                self._tail, memory_format=torch.contiguous_format
            )
        self._layers = {
            name: _PagedLayerKV(pages[0], pages[1], tail)
            for name, pages, tail in zip(
                layers, self._pages.unbind(0), self._tail.unbind(0), strict=True
            )
        }
        self._query_offsets = torch.arange(width + 1, dtype=torch.int32, device=self._device)
        self._prefix_page_ids = torch.arange(prefix_pages, dtype=torch.int32, device=self._device)
        self._private_page_ids = torch.arange(
            prefix_pages, prefix_pages + private_pages, dtype=torch.int32, device=self._device
        ).view(width, _PRIVATE_PAGES_PER_BEAM)

    @property
    def device_bytes(self) -> int:
        """Persistent workspace bytes, including the shared copy of the prefix."""
        reorder_bytes = 0 if self._reorder_buffer is None else self._reorder_buffer.nbytes
        return reorder_bytes + sum(
            tensor.nbytes
            for tensor in (
                self._pages,
                self._query_offsets,
                self._prefix_page_ids,
                self._private_page_ids,
            )
        )

    def prepare_prompt(
        self,
        block_ids: torch.Tensor,
        prompt_length: int,
        *,
        source_caches: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        if self._prompt_length is not None:
            raise RuntimeError("MLU paged Beam KV still owns the previous prompt")
        if prompt_length > self._max_prompt_length:
            raise ValueError("MLU paged Beam prompt exceeds the allocated workspace")
        num_blocks = _check_prompt_blocks(block_ids, prompt_length, self._block_size, self._device)
        full_pages, partial_tokens = divmod(prompt_length, self._block_size)
        source_pages = block_ids[:num_blocks].long()
        caches = self._native_caches if source_caches is None else source_caches
        for name, (key, value) in caches.items():
            layer = self._layers[name]
            for index, (source, shared) in enumerate(
                ((key, layer.key_cache), (value, layer.value_cache))
            ):
                if full_pages:
                    torch.index_select(
                        source, 0, source_pages[:full_pages], out=shared[:full_pages]
                    )
                if partial_tokens:
                    partial = source.index_select(0, source_pages[full_pages:])[
                        0, :, :partial_tokens
                    ]
                    layer.private[index, :, 0, :, :partial_tokens].copy_(partial)
        self._prompt_length = prompt_length

    def decode(
        self,
        block_ids: torch.Tensor,
        prompt_length: int,
        active_rows: torch.Tensor,
        suffix_length: int,
    ) -> AbstractContextManager[None]:
        _check_active_rows(active_rows, self._width, self._device)
        if self._prompt_length != prompt_length:
            raise RuntimeError("MLU paged Beam Decode requires an initialized prompt")
        if not 1 <= suffix_length <= _MAX_SUFFIX_LENGTH:
            raise ValueError("MLU paged Beam Decode requires one or two suffix tokens")
        full_pages, partial_tokens = divmod(prompt_length, self._block_size)
        private_page, private_offset = divmod(partial_tokens + suffix_length - 1, self._block_size)
        kv_length = prompt_length + suffix_length
        return _activate_decode(
            _PagedDecodeContext(
                self._layers,
                self._block_tables(self._width, full_pages, private_page),
                active_rows,
                self._query_offsets,
                self._query_offsets * kv_length,
                kv_length,
                private_page,
                private_offset,
            )
        )

    def decode_suffix(
        self, prompt_length: int, suffix_length: int, requests: int
    ) -> AbstractContextManager[None]:
        """Recompute a batch of private suffixes against one read-only prefix."""
        if (
            self._prompt_length != prompt_length
            or not 1 <= suffix_length <= _MAX_SUFFIX_LENGTH
            or not 1 <= requests <= self._width
        ):
            raise ValueError("Invalid MLU paged suffix geometry")
        full_pages, partial_tokens = divmod(prompt_length, self._block_size)
        slots = tuple(
            divmod(partial_tokens + offset, self._block_size) for offset in range(suffix_length)
        )
        offsets = self._query_offsets[: requests + 1]
        kv_length = prompt_length + suffix_length
        return _activate_decode(
            _PagedSuffixContext(
                self._layers,
                self._block_tables(requests, full_pages, slots[-1][0]),
                offsets * suffix_length,
                offsets * kv_length,
                slots,
                kv_length,
                requests,
            )
        )

    def _block_tables(self, rows: int, full_pages: int, private_page: int) -> torch.Tensor:
        return torch.cat(
            (
                self._prefix_page_ids[:full_pages].expand(rows, -1),
                self._private_page_ids[:rows, : private_page + 1],
            ),
            dim=1,
        )

    def reorder(self, parent_indices: torch.Tensor, active_rows: torch.Tensor) -> None:
        if self._reorder_buffer is None:
            raise RuntimeError("MLU paged suffix workspace does not retain prior suffixes")
        safe_parents = _safe_parents(parent_indices, active_rows, self._width, self._device)
        # The gather snapshots all parents before writing any destination page.
        torch.index_select(self._tail, 2, safe_parents, out=self._reorder_buffer)
        self._reorder_buffer.masked_fill_(~active_rows[None, None, :, None, None, None, None], 0)
        self._tail.copy_(self._reorder_buffer)

    def reset(self) -> None:
        if self._reorder_buffer is not None:
            self._tail.zero_()
        self._prompt_length = None


class MLUPackedBeamKVPool:
    """Own one packed prefix per layer and reuse one staging tile on the model stream."""

    @staticmethod
    def estimate_device_bytes(
        specs: Mapping[str, KVCacheSpec],
        max_prompt_length: int,
        tile_tokens: int,
        full_query_heads: int = 0,
    ) -> int:
        token_bytes = [spec.page_size_bytes // spec.block_size for spec in specs.values()]
        offsets = 2 * (tile_tokens // 2 + 1) * torch.int32.itemsize
        query_bytes = 0
        if full_query_heads:
            spec = next(iter(specs.values()))
            query_bytes = 2 * tile_tokens * full_query_heads * spec.head_size * spec.dtype.itemsize
        return (
            max_prompt_length * sum(token_bytes)
            + tile_tokens * token_bytes[0]
            + offsets
            + query_bytes
        )

    def __init__(
        self,
        layers: Mapping[str, Attention],
        *,
        max_prompt_length: int,
        tile_tokens: int,
        full_query_heads: int = 0,
    ) -> None:
        self._native_caches = _native_prefix_caches(layers, 1)
        first_key = next(iter(self._native_caches.values()))[0]
        self._device = first_key.device
        _, kv_heads, self._block_size, head_size = first_key.shape
        max_blocks = (max_prompt_length + self._block_size - 1) // self._block_size
        if max_prompt_length < 1 or tile_tokens < max(
            max_prompt_length + _MAX_SUFFIX_LENGTH, max_blocks * self._block_size
        ):
            raise ValueError("MLU packed staging tile must cover the prompt pages and suffix")
        self._tile_tokens = tile_tokens
        self._max_prompt_length = max_prompt_length
        self._prompt_length: int | None = None
        self._prefixes = first_key.new_empty(
            (len(layers), 2, max_prompt_length, kv_heads, head_size)
        )
        self._layers = dict(zip(layers, self._prefixes.unbind(0), strict=True))
        self._staging = first_key.new_empty((2, tile_tokens, kv_heads, head_size))
        self._query_tile = (
            first_key.new_empty((2, tile_tokens, full_query_heads, head_size))
            if full_query_heads
            else None
        )
        # The shortest supported packed sequence has one prompt and one suffix token.
        self._query_offsets = torch.empty(
            tile_tokens // 2 + 1, dtype=torch.int32, device=self._device
        )
        self._kv_offsets = torch.empty_like(self._query_offsets)

    @property
    def device_bytes(self) -> int:
        query_bytes = self._query_tile.nbytes if self._query_tile is not None else 0
        return query_bytes + sum(
            tensor.nbytes
            for tensor in (self._prefixes, self._staging, self._query_offsets, self._kv_offsets)
        )

    def prepare_prompt(
        self,
        block_ids: torch.Tensor,
        prompt_length: int,
        *,
        source_caches: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        if self._prompt_length is not None:
            raise RuntimeError("MLU packed Beam KV still owns the previous prompt")
        if prompt_length > self._max_prompt_length:
            raise ValueError("MLU packed Beam prompt exceeds the allocated workspace")
        num_blocks = _check_prompt_blocks(block_ids, prompt_length, self._block_size, self._device)
        caches = self._native_caches if source_caches is None else source_caches
        if caches.keys() != self._layers.keys():
            raise ValueError("MLU packed Beam requires a source cache for every attention layer")
        full_pages, partial_tokens = divmod(prompt_length, self._block_size)
        _, _, kv_heads, head_size = self._staging.shape
        # Prefix preparation uses the same staging tile as the suffix kernels.
        # Gather in native LBHNC layout, then transpose directly into packed storage.
        gathered = self._staging[:, : num_blocks * self._block_size].view(
            2, num_blocks, kv_heads, self._block_size, head_size
        )
        for name, sources in caches.items():
            for source, pages, prefix in zip(sources, gathered, self._layers[name], strict=True):
                if (
                    source.shape[1:] != pages.shape[1:]
                    or source.device != self._device
                    or source.dtype != self._staging.dtype
                ):
                    raise ValueError("Invalid MLU packed Beam source cache geometry")
                torch.index_select(source, 0, block_ids[:num_blocks], out=pages)
                _copy_packed_prefix(pages, prefix, full_pages, partial_tokens)
        self._prompt_length = prompt_length

    def decode_suffix(
        self, prompt_length: int, suffix_length: int, requests: int, *, full_query: bool = False
    ) -> AbstractContextManager[None]:
        kv_length = prompt_length + suffix_length
        if (
            self._prompt_length != prompt_length
            or not 1 <= suffix_length <= _MAX_SUFFIX_LENGTH
            or not 1 <= requests <= self._tile_tokens // kv_length
        ):
            raise ValueError("Invalid MLU packed suffix geometry")
        query_offsets = self._query_offsets[: requests + 1]
        kv_offsets = self._kv_offsets[: requests + 1]
        torch.arange(0, (requests + 1) * kv_length, kv_length, out=kv_offsets)
        query_tile = None
        if full_query:
            if self._query_tile is None:
                raise RuntimeError("MLU packed Beam has no full-query workspace")
            query_tile = self._query_tile[:, : requests * kv_length]
            query_tile[0].zero_()
            query_offsets = kv_offsets
        else:
            torch.arange(0, (requests + 1) * suffix_length, suffix_length, out=query_offsets)
        return _activate_decode(
            _PackedSuffixContext(
                self._layers,
                self._staging,
                query_offsets,
                kv_offsets,
                prompt_length,
                suffix_length,
                requests,
                query_tile,
            )
        )

    def reset(self) -> None:
        self._prompt_length = None


class MLULongPagedTailKVPool:
    """Reuse per-layer BF16 prefix pages and one wave's private tail pages."""

    @staticmethod
    def _geometry(
        max_prompt_length: int,
        tile_tokens: int,
        block_size: int,
        full_query_heads: int,
        retained_prefix_queries: int,
    ) -> tuple[int, int, int]:
        if (
            block_size != 16
            or max_prompt_length < block_size
            or max_prompt_length % block_size
            or not 1 <= retained_prefix_queries <= max_prompt_length
            or full_query_heads <= 0
            or tile_tokens < max_prompt_length + _MAX_PRIVATE_TAIL_LENGTH
        ):
            raise ValueError("Invalid MLU long paged tail workspace geometry")
        return (
            max_prompt_length // block_size,
            (_MAX_PRIVATE_TAIL_LENGTH + block_size - 1) // block_size,
            tile_tokens // (max_prompt_length + _MAX_PRIVATE_TAIL_LENGTH),
        )

    @staticmethod
    def estimate_device_bytes(
        specs: Mapping[str, KVCacheSpec],
        max_prompt_length: int,
        tile_tokens: int,
        full_query_heads: int = 0,
        *,
        retained_prefix_queries: int = 0,
    ) -> int:
        spec = next(iter(specs.values()))
        prefix_pages, tail_pages, wave_rows = MLULongPagedTailKVPool._geometry(
            max_prompt_length,
            tile_tokens,
            spec.block_size,
            full_query_heads,
            retained_prefix_queries,
        )
        layers = len(specs)
        page_bytes = prefix_pages * sum(s.page_size_bytes for s in specs.values())
        page_bytes += tail_pages * wave_rows * spec.page_size_bytes
        query_tokens = layers * retained_prefix_queries + 2 * wave_rows * (
            retained_prefix_queries + _MAX_PRIVATE_TAIL_LENGTH
        )
        query_bytes = query_tokens * full_query_heads * spec.head_size * torch.bfloat16.itemsize
        metadata_items = (
            layers * max_prompt_length
            + layers * wave_rows * (prefix_pages + tail_pages)
            + 2 * _MAX_SUFFIX_LENGTH * (wave_rows + 1)
            + sum(
                wave_rows * (_PRIVATE_TAIL_PROMPT_LENGTH + depth)
                for depth in range(1, _MAX_SUFFIX_LENGTH + 1)
            )
        )
        return page_bytes + query_bytes + metadata_items * torch.int32.itemsize

    def __init__(
        self,
        layers: Mapping[str, Attention],
        *,
        max_prompt_length: int,
        tile_tokens: int,
        full_query_heads: int = 0,
        retained_prefix_queries: int = 0,
    ) -> None:
        caches = _native_prefix_caches(layers, 1)
        first_key = next(iter(caches.values()))[0]
        device = first_key.device
        _, kv_heads, block_size, head_size = first_key.shape
        prefix_pages, tail_pages, wave_rows = self._geometry(
            max_prompt_length, tile_tokens, block_size, full_query_heads, retained_prefix_queries
        )
        shared_pages = len(layers) * prefix_pages
        self._max_prompt_length = max_prompt_length
        self._wave_rows = wave_rows
        self._retained_prefix_queries = retained_prefix_queries
        self._has_prefix = False
        self._layer_indices = {name: index for index, name in enumerate(layers)}
        self._pages = first_key.new_empty(
            (2, shared_pages + wave_rows * tail_pages, kv_heads, block_size, head_size)
        )
        self._q_prefixes = first_key.new_empty(
            (len(layers), retained_prefix_queries, full_query_heads, head_size)
        )
        self._prefix_queries = dict(zip(layers, self._q_prefixes.unbind(0), strict=True))
        self._query_tile = first_key.new_empty(
            (
                2,
                wave_rows * (retained_prefix_queries + _MAX_PRIVATE_TAIL_LENGTH),
                full_query_heads,
                head_size,
            )
        )
        self._prefix_slots = torch.arange(
            shared_pages * block_size, dtype=torch.int32, device=device
        ).view(len(layers), max_prompt_length)
        prefix_ids = torch.arange(shared_pages, dtype=torch.int32, device=device).view(
            len(layers), 1, prefix_pages
        )
        tail_ids = torch.arange(
            shared_pages, shared_pages + wave_rows * tail_pages, dtype=torch.int32, device=device
        ).view(1, wave_rows, tail_pages)
        self._block_tables = torch.cat(
            (prefix_ids.expand(-1, wave_rows, -1), tail_ids.expand(len(layers), -1, -1)),
            dim=-1,
        )
        self._tail_geometry = {}
        beam_offsets = torch.arange(wave_rows + 1, dtype=torch.int32, device=device)
        for depth in range(1, _MAX_SUFFIX_LENGTH + 1):
            tail_length = _PRIVATE_TAIL_PROMPT_LENGTH + depth
            tail_tokens = torch.arange(tail_length, dtype=torch.int32, device=device)
            slots = tail_ids[0, :, :1] * block_size + tail_tokens
            self._tail_geometry[tail_length] = (
                beam_offsets * (retained_prefix_queries + tail_length),
                beam_offsets * (max_prompt_length + tail_length),
                slots.flatten(),
            )

    @property
    def device_bytes(self) -> int:
        metadata_bytes = sum(
            tensor.nbytes for geometry in self._tail_geometry.values() for tensor in geometry
        )
        return metadata_bytes + sum(
            tensor.nbytes
            for tensor in (
                self._pages,
                self._q_prefixes,
                self._query_tile,
                self._prefix_slots,
                self._block_tables,
            )
        )

    @contextmanager
    def capture_reference(self, prompt_length: int) -> Iterator[None]:
        """Write the stable prefix directly to each layer's shared pages."""
        if self._has_prefix or prompt_length != self._max_prompt_length:
            raise ValueError("Invalid MLU long paged tail reference prompt")

        def store(name: str, key: torch.Tensor, value: torch.Tensor) -> None:
            key_cache, value_cache = self._pages.unbind(0)
            slots = self._prefix_slots[self._layer_indices[name]]
            _mlu_ops.reshape_paged_cache(
                key.contiguous(), value.contiguous(), key_cache, value_cache, slots
            )

        with _capture_reference_prefix(
            self._prefix_queries, prompt_length, store, prefix_queries=self._prefix_queries
        ):
            yield
        self._has_prefix = True

    def decode_suffix(
        self, prompt_length: int, suffix_length: int, requests: int, *, full_query: bool = True
    ) -> AbstractContextManager[None]:
        if (
            not self._has_prefix
            or prompt_length != self._max_prompt_length
            or suffix_length not in self._tail_geometry
            or not 1 <= requests <= self._wave_rows
            or not full_query
        ):
            raise ValueError("Invalid MLU long paged tail suffix geometry")
        query_offsets, kv_offsets, slots = self._tail_geometry[suffix_length]
        query_length = self._retained_prefix_queries + suffix_length
        return _activate_decode(
            _LongPagedTailContext(
                self._layer_indices,
                self._pages,
                self._block_tables,
                slots[: requests * suffix_length],
                query_offsets[: requests + 1],
                kv_offsets[: requests + 1],
                prompt_length,
                suffix_length,
                requests,
                self._query_tile[:, : requests * query_length],
                self._prefix_queries,
            )
        )

    def reset(self) -> None:
        self._has_prefix = False


class MLURaggedPackedBeamKVPool:
    """Keep cold native prompt KV and reuse one packed suffix tile across layers."""

    @staticmethod
    def estimate_device_bytes(
        specs: Mapping[str, KVCacheSpec],
        width: int,
        max_batch_size: int,
        max_prompt_length: int,
        *,
        tile_tokens: int | None = None,
        full_query_heads: int = 0,
    ) -> int:
        token_sizes = [spec.page_size_bytes // spec.block_size for spec in specs.values()]
        rows = width * max_batch_size
        required = rows * (max_prompt_length + _MAX_SUFFIX_LENGTH)
        tile_tokens = required if tile_tokens is None else min(tile_tokens, required)
        prefix = max_batch_size * max_prompt_length * sum(token_sizes)
        staging = tile_tokens * token_sizes[0]
        offsets = 2 * (rows + 1) * torch.int32.itemsize
        query_bytes = 0
        if full_query_heads:
            spec = next(iter(specs.values()))
            query_bytes = 2 * tile_tokens * full_query_heads * spec.head_size * spec.dtype.itemsize
        return prefix + staging + offsets + rows * torch.bool.itemsize + query_bytes

    def __init__(
        self,
        layers: Mapping[str, Attention],
        width: int,
        max_batch_size: int,
        *,
        max_prompt_length: int,
        tile_tokens: int | None = None,
        full_query_heads: int = 0,
    ) -> None:
        rows = width * max_batch_size
        required = rows * (max_prompt_length + _MAX_SUFFIX_LENGTH)
        tile_tokens = required if tile_tokens is None else min(tile_tokens, required)
        if (
            max_batch_size < 1
            or max_prompt_length < 1
            or tile_tokens < max_prompt_length + _MAX_SUFFIX_LENGTH
        ):
            raise ValueError("Invalid MLU ragged packed Beam pool capacity")
        caches = _native_prefix_caches(layers, width)
        first_key = next(iter(caches.values()))[0]
        self._device = first_key.device
        _, kv_heads, self._block_size, head_size = first_key.shape
        self._width = width
        self._max_batch_size = max_batch_size
        self._max_prompt_length = max_prompt_length
        self._prompt_lengths: dict[int, int] = {}
        self._prefixes = first_key.new_empty(
            (len(layers), 2, max_batch_size, max_prompt_length, kv_heads, head_size)
        )
        self._layers = dict(zip(layers, self._prefixes.unbind(0), strict=True))
        self._staging = first_key.new_empty((2, tile_tokens, kv_heads, head_size))
        self._query_tile = (
            first_key.new_empty((2, tile_tokens, full_query_heads, head_size))
            if full_query_heads
            else None
        )
        self._query_offsets = torch.empty(rows + 1, dtype=torch.int32, device=self._device)
        self._kv_offsets = torch.empty_like(self._query_offsets)
        self._active_rows = torch.empty(rows, dtype=torch.bool, device=self._device)

    @property
    def device_bytes(self) -> int:
        query_bytes = self._query_tile.nbytes if self._query_tile is not None else 0
        return query_bytes + sum(
            tensor.nbytes
            for tensor in (
                self._prefixes,
                self._staging,
                self._query_offsets,
                self._kv_offsets,
                self._active_rows,
            )
        )

    def copy_prompt(
        self,
        item_index: int,
        prompt_length: int,
        source_caches: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        if (
            not 0 <= item_index < self._max_batch_size
            or not 1 <= prompt_length <= self._max_prompt_length
            or item_index in self._prompt_lengths
            or source_caches.keys() != self._layers.keys()
        ):
            raise ValueError("Invalid MLU ragged packed Beam prompt geometry")
        full_pages, partial_tokens = divmod(prompt_length, self._block_size)
        num_blocks = full_pages + bool(partial_tokens)
        _, _, kv_heads, head_size = self._staging.shape
        for name, sources in source_caches.items():
            for source, prefix in zip(sources, self._layers[name][:, item_index], strict=True):
                if (
                    source.shape[1:] != (kv_heads, self._block_size, head_size)
                    or source.size(0) < num_blocks
                    or source.device != self._device
                    or source.dtype != self._staging.dtype
                ):
                    raise ValueError("Invalid MLU ragged packed Beam source cache geometry")
                # Cold seeding writes consecutive physical pages starting at zero.
                _copy_packed_prefix(source, prefix, full_pages, partial_tokens)
        self._prompt_lengths[item_index] = prompt_length

    def decode_suffix(
        self, prompt_lengths: tuple[int, ...], suffix_length: int, active_rows: torch.Tensor
    ) -> AbstractContextManager[None]:
        if self._prompt_lengths != dict(enumerate(prompt_lengths)):
            raise ValueError("MLU ragged packed Beam requires a complete cold-seeded batch")
        groups = tuple((item, self._width) for item in range(len(prompt_lengths)))
        return self.decode_wave(groups, suffix_length, active_rows)

    def decode_wave(
        self,
        groups: tuple[tuple[int, int], ...],
        suffix_length: int,
        active_rows: torch.Tensor,
        *,
        full_query: bool = False,
    ) -> AbstractContextManager[None]:
        """Pack bounded groups of continuations from the stored prompt prefixes."""
        if (
            not groups
            or not 1 <= suffix_length <= _MAX_SUFFIX_LENGTH
            or any(
                index not in self._prompt_lengths or not 1 <= count <= self._width
                for index, count in groups
            )
        ):
            raise ValueError("Invalid MLU ragged packed Beam groups")
        prompt_groups = tuple((item, self._prompt_lengths[item], count) for item, count in groups)
        counts = tuple(count for _, _, count in prompt_groups)
        kv_lengths = tuple(length + suffix_length for _, length, _ in prompt_groups)
        rows = sum(counts)
        kv_tokens = sum(length * count for length, count in zip(kv_lengths, counts, strict=True))
        if rows > self._active_rows.numel() or kv_tokens > self._staging.size(1):
            raise ValueError("MLU ragged packed suffix exceeds staging capacity")
        _check_active_rows(active_rows, rows, self._device)
        live = self._active_rows[:rows]
        live.copy_(active_rows)
        kv_offsets = self._kv_offsets[: rows + 1]
        kv_offsets.copy_(_ragged_offsets(kv_lengths, counts, self._device))
        if full_query:
            if self._query_tile is None or any(length != kv_lengths[0] for length in kv_lengths):
                raise ValueError("MLU full-query wave requires equal KV lengths and a query tile")
            query_tile = self._query_tile[:, :kv_tokens]
            query_tile[0].zero_()
            query_offsets = kv_offsets
        else:
            query_tile = None
            query_offsets = self._query_offsets[: rows + 1]
            torch.arange(0, (rows + 1) * suffix_length, suffix_length, out=query_offsets)
        return _activate_decode(
            _RaggedPackedSuffixContext(
                self._layers,
                self._staging[:, :kv_tokens],
                query_offsets,
                kv_offsets,
                live,
                prompt_groups,
                suffix_length,
                query_tile,
            )
        )

    def reset(self) -> None:
        self._prompt_lengths.clear()


class MLUBeamAttentionBackend(TMOFlashAttentionBackend):
    """Retain the native KV layout, prefill backend, and metadata builder."""

    @staticmethod
    def get_impl_cls() -> type[MLUBeamAttentionImpl]:
        return MLUBeamAttentionImpl


class MLUBeamAttentionImpl(TMOFlashAttentionImpl):
    def get_beam_prefix_cache(
        self, layer: Attention, cache: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if cache is None:
            cache = layer.kv_cache
        if (
            self.attn_type != "decoder"
            or self.is_mla
            or self.sliding_window != (-1, -1)
            or self.alibi_slopes is not None
            or self.sinks is not None
            or self.logits_soft_cap != 0
            or self.kv_sharing_target_layer_name is not None
            or cache.ndim != 4
            or cache.dtype != torch.bfloat16
            or cache.device.type != "mlu"
        ):
            raise ValueError(
                f"Unsupported MLU Beam attention geometry for layer {layer.layer_name}"
            )
        key, value, key_scale, value_scale = self._get_kv_cache(cache, layer, False)
        if (
            key_scale is not None
            or value_scale is not None
            or key.shape != value.shape
            or key.shape[1] != self.num_kv_heads
            or key.shape[-1] != self.head_size
            or key.shape[2] < 1
        ):
            raise ValueError(f"Expected unquantized native LBHNC KV for layer {layer.layer_name}")
        return key, value

    def _attend(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        query_offsets: torch.Tensor,
        kv_offsets: torch.Tensor,
        kv_length: int,
        block_tables: torch.Tensor | None = None,
        *,
        max_query_length: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result, lse = _mlu_ops.flash_attention(
            q=query,
            k=key,
            v=value,
            out=output,
            cu_seq_lens_q=query_offsets,
            cu_seq_lens_kv=kv_offsets,
            alibi_slope=None,
            attn_bias=None,
            max_seq_len_q=max_query_length,
            max_seq_len_kv=kv_length,
            softmax_scale=self.scale,
            is_causal=False,
            compute_dtype=torch.float32,
            return_lse=True,
            block_tables=block_tables,
        )
        if (
            lse is None
            or lse.dtype != torch.float32
            or lse.device != query.device
            or lse.shape != (query.shape[1], query.shape[0])
        ):
            raise RuntimeError("MLU Beam attention requires packed FP32 log-sum-exp")
        return result, lse.transpose(0, 1).unsqueeze(-1)

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output=None,
        output_scale=None,
        output_block_scale=None,
        kwargs=None,
    ):
        decode = _ACTIVE_DECODE.get()
        if decode is None:
            capture = _CAPTURE_REFERENCE_PREFIX.get()
            if capture is not None:
                capture(layer.layer_name, query, key, value)
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output=output,
                output_scale=output_scale,
                output_block_scale=output_block_scale,
                kwargs=kwargs if kwargs is not None else {},
            )
        if isinstance(decode, MLUGroupedParentKVDecodeContext):
            if output_scale is not None or output_block_scale is not None:
                raise ValueError("MLU grouped parent KV Decode requires unquantized output")
            return self._forward_grouped_parent_kv(decode, layer, query, key, value, output)
        if isinstance(decode, MLUParentKVDecodeContext):
            if output_scale is not None or output_block_scale is not None:
                raise ValueError("MLU parent KV Decode requires unquantized output")
            return self._forward_parent_kv(decode, layer, query, key, value, output)
        if isinstance(
            decode,
            (
                _PagedSuffixContext,
                _PackedSuffixContext,
                _LongPagedTailContext,
                _RaggedPackedSuffixContext,
            ),
        ):
            if output_scale is not None or output_block_scale is not None:
                raise ValueError("MLU Beam suffix attention requires unquantized output")
            return self._forward_suffix(decode, layer, query, key, value, output)
        layer_kv = decode.layers.get(layer.layer_name)
        if layer_kv is None:
            raise RuntimeError(f"No MLU Beam KV allocated for layer {layer.layer_name}")
        width = decode.active_rows.numel()
        if (
            output is None
            or output_scale is not None
            or output_block_scale is not None
            or query.shape != (width, self.num_heads, self.head_size)
            or output.shape != query.shape
            or query.dtype != torch.bfloat16
            or key is None
            or value is None
            or key.shape != value.shape
            or key.shape != (width, self.num_kv_heads, self.head_size)
        ):
            raise RuntimeError("Unexpected MLU Beam Decode attention inputs")

        query = query.contiguous()
        active = decode.active_rows[:, None, None]
        if isinstance(decode, _PagedDecodeContext):
            paged = decode.layers[layer.layer_name]
            key_slot, value_slot = paged.private[
                :, :, decode.private_page, :, decode.private_offset
            ].unbind(0)
            key_slot.copy_(torch.where(active, key, key_slot))
            value_slot.copy_(torch.where(active, value, value_slot))
            result, _ = self._attend(
                query,
                paged.key_cache,
                paged.value_cache,
                output,
                decode.query_offsets,
                decode.kv_offsets,
                decode.kv_length,
                decode.block_tables,
            )
            return result.masked_fill_(~active, 0)

        layer_kv = decode.layers[layer.layer_name]
        suffix = layer_kv.suffix
        key_slot, value_slot = suffix[:, :, decode.suffix_length - 1].unbind(0)
        key_slot.copy_(torch.where(active, key, key_slot))
        value_slot.copy_(torch.where(active, value, value_slot))
        prefix_output, prefix_lse = self._attend(
            query,
            layer_kv.paged_key,
            layer_kv.paged_value,
            output,
            decode.query_offsets,
            decode.prefix_offsets,
            decode.prompt_length,
            decode.block_tables,
        )
        packed_key, packed_value = (
            part[:, : decode.suffix_length].flatten(0, 1).contiguous() for part in suffix.unbind(0)
        )
        suffix_output, suffix_lse = self._attend(
            query,
            packed_key,
            packed_value,
            torch.empty_like(output),
            decode.query_offsets,
            decode.suffix_offsets,
            decode.suffix_length,
        )
        total_lse = torch.logaddexp(prefix_lse, suffix_lse)
        merged = (
            prefix_output.float() * (prefix_lse - total_lse).exp()
            + suffix_output.float() * (suffix_lse - total_lse).exp()
        )
        output.copy_(merged.masked_fill_(~active, 0))
        return output

    def _forward_grouped_parent_kv(
        self,
        decode: MLUGroupedParentKVDecodeContext,
        layer: Attention,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        output: torch.Tensor | None,
    ) -> torch.Tensor:
        rows = decode.active_rows.numel()
        if (
            output is None
            or key is None
            or value is None
            or query.dtype != torch.bfloat16
            or query.dtype != key.dtype
            or query.dtype != value.dtype
            or query.shape != (rows, self.num_heads, self.head_size)
            or output.shape != query.shape
            or key.shape != (rows, self.num_kv_heads, self.head_size)
            or value.shape != key.shape
        ):
            raise RuntimeError("Unexpected MLU grouped parent KV Decode inputs")

        name = layer.layer_name
        prefix_k, prefix_v = decode.native_kv[name]
        query = query.contiguous()
        if decode.split_prefix is None:
            prefix, prefix_lse = self._attend(
                query,
                prefix_k,
                prefix_v,
                output,
                decode.prefix_query_offsets,
                decode.prefix_kv_offsets,
                decode.max_prompt_length,
                decode.prefix_tables,
                max_query_length=decode.width,
            )
        else:
            from .beam_prefix_mlu import merge_mlu_prefix_pair

            split = decode.split_prefix
            split_query = query.repeat(2, 1, 1)
            partial, partial_lse = self._attend(
                split_query,
                prefix_k,
                prefix_v,
                torch.empty_like(split_query),
                split.query_offsets,
                split.kv_offsets,
                split.max_length,
                split.block_tables,
                max_query_length=decode.width,
            )
            prefix, prefix_lse = merge_mlu_prefix_pair(output, partial, partial_lse)

        suffix_k, suffix_v = decode.suffix_kv[decode.layer_indices[name]].unbind(0)
        depth = decode.depth
        if _supports_mlu_short_suffix(self.head_size):
            from .beam_short_suffix_mlu import merge_mlu_short_suffix

            merge_mlu_short_suffix(
                output,
                query,
                key,
                value,
                prefix,
                prefix_lse,
                suffix_k,
                suffix_v,
                decode.active_rows,
                self.scale,
                depth,
                parent_ids=decode.parent_ids,
                beam_width=decode.width,
            )
            return output
        suffix_k[:, depth - 1].copy_(key)
        suffix_v[:, depth - 1].copy_(value)
        if depth == 1:
            packed_key, packed_value = key.contiguous(), value.contiguous()
        else:
            packed_key, packed_value = suffix_k.flatten(0, 1), suffix_v.flatten(0, 1)
        suffix, suffix_lse = self._attend(
            query,
            packed_key,
            packed_value,
            torch.empty_like(output),
            decode.query_offsets,
            decode.suffix_kv_offsets,
            depth,
        )
        total_lse = torch.logaddexp(prefix_lse, suffix_lse)
        merged = (
            prefix.float() * (prefix_lse - total_lse).exp()
            + suffix.float() * (suffix_lse - total_lse).exp()
        )
        output.copy_(merged.masked_fill_(~decode.active_rows[:, None, None], 0))
        return output

    def _forward_parent_kv(
        self,
        decode: MLUParentKVDecodeContext,
        layer: Attention,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        output: torch.Tensor | None,
    ) -> torch.Tensor:
        rows = decode.context_lengths.numel()
        if (
            output is None
            or key is None
            or value is None
            or query.dtype != key.dtype
            or query.dtype != value.dtype
            or query.dtype != torch.bfloat16
            or query.shape != (rows, self.num_heads, self.head_size)
            or output.shape != query.shape
            or key.shape != (rows, self.num_kv_heads, self.head_size)
            or value.shape != key.shape
        ):
            raise RuntimeError("Unexpected MLU parent KV Decode inputs")
        key_cache, value_cache = decode.pages[decode.layer_indices[layer.layer_name]].unbind(0)
        _mlu_ops.reshape_paged_cache(
            key.contiguous(), value.contiguous(), key_cache, value_cache, decode.private_slots
        )
        _mlu_ops.single_query_cached_kv_attn(
            q=query.contiguous(),
            k_cache=key_cache,
            v_cache=value_cache,
            out=output,
            block_tables=decode.block_tables,
            context_lens=decode.context_lengths,
            k_cache_quant_scale=None,
            v_cache_quant_scale=None,
            alibi_slopes=None,
            max_contxt_len=decode.kv_length,
            windows_size_left=-1,
            windows_size_right=-1,
            softmax_scale=self.scale,
            q_head_dim=1,
            seq_q=1,
            query_start_loc=decode.query_offsets,
            return_lse=False,
        )
        return output.masked_fill_(~decode.active_rows[:, None, None], 0)

    def _forward_suffix(
        self,
        decode: _PagedSuffixContext
        | _PackedSuffixContext
        | _LongPagedTailContext
        | _RaggedPackedSuffixContext,
        layer: Attention,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        output: torch.Tensor | None,
    ) -> torch.Tensor:
        depth = (
            len(decode.slots) if isinstance(decode, _PagedSuffixContext) else decode.suffix_length
        )
        tokens = decode.requests * depth
        kv_shape = (query.shape[0], self.num_kv_heads, self.head_size)
        if (
            tokens > query.shape[0]
            or query.shape[1:] != (self.num_heads, self.head_size)
            or query.dtype != torch.bfloat16
            or output is None
            or output.shape != query.shape
            or key is None
            or value is None
            or key.shape != kv_shape
            or value.shape != kv_shape
        ):
            raise RuntimeError("Unexpected MLU Beam suffix attention inputs")
        if isinstance(decode, _PagedSuffixContext):
            paged = decode.layers[layer.layer_name]
            for offset, (page, slot) in enumerate(decode.slots):
                key_slot, value_slot = paged.private[:, : decode.requests, page, :, slot].unbind(0)
                key_slot.copy_(key[offset:tokens:depth])
                value_slot.copy_(value[offset:tokens:depth])
            key_cache, value_cache = paged.key_cache, paged.value_cache
            block_tables = decode.block_tables
        elif isinstance(decode, _LongPagedTailContext):
            key_cache, value_cache = decode.pages.unbind(0)
            # Only the mutable suffix goes to the wave's reusable private pages.
            _mlu_ops.reshape_paged_cache(
                key[:tokens].contiguous(),
                value[:tokens].contiguous(),
                key_cache,
                value_cache,
                decode.private_slots,
            )
            block_tables = decode.block_tables[decode.layer_indices[layer.layer_name]][
                : decode.requests
            ]
        elif isinstance(decode, _RaggedPackedSuffixContext):
            prefixes = decode.prefixes[layer.layer_name]
            start = 0
            token_start = 0
            for index, prompt_length, count in decode.prompt_groups:
                kv_length = prompt_length + depth
                stop = start + count * kv_length
                group = decode.staging[:, start:stop].unflatten(1, (count, kv_length))
                group[:, :, :prompt_length].copy_(prefixes[:, index, :prompt_length].unsqueeze(1))
                token_stop = token_start + count * depth
                for staging, suffix in zip(group.unbind(0), (key, value), strict=True):
                    staging[:, prompt_length:].copy_(
                        suffix[token_start:token_stop].unflatten(0, (count, depth))
                    )
                start = stop
                token_start = token_stop
            key_cache, value_cache = decode.staging.unbind(0)
            block_tables = None
        else:
            prompt = decode.prefixes[layer.layer_name]
            packed = decode.staging[:, : decode.requests * decode.kv_length]
            for staging, prefix, suffix in zip(packed, prompt, (key, value), strict=True):
                requests = staging.unflatten(0, (decode.requests, decode.kv_length))
                requests[:, : decode.prompt_length].copy_(prefix[: decode.prompt_length])
                requests[:, decode.prompt_length :].copy_(
                    suffix[:tokens].unflatten(0, (decode.requests, depth))
                )
            key_cache, value_cache = packed.unbind(0)
            block_tables = None
        q = query[:tokens].contiguous()
        attn_out = output[:tokens]
        query_length = depth
        if (
            isinstance(
                decode, (_PackedSuffixContext, _LongPagedTailContext, _RaggedPackedSuffixContext)
            )
            and decode.query_tile is not None
        ):
            # Preserve the Prefill causal alignment. Only suffix outputs
            # participate in the remainder of the model forward.
            q, attn_out = decode.query_tile.unbind(0)
            if isinstance(decode, _LongPagedTailContext):
                query_length = q.shape[0] // decode.requests
                query_rows = q.unflatten(0, (decode.requests, query_length))
                prefix_rows = query_length - depth
                # Supply the real preceding queries for bottom-right causal alignment.
                query_rows[:, :prefix_rows].copy_(
                    decode.prefix_queries[layer.layer_name][:prefix_rows]
                )
            else:
                query_length = decode.kv_length
                query_rows = q.unflatten(0, (decode.requests, query_length))
            query_rows[:, -depth:].copy_(query[:tokens].unflatten(0, (decode.requests, depth)))
        _mlu_ops.flash_attention(
            q=q,
            k=key_cache,
            v=value_cache,
            out=attn_out,
            cu_seq_lens_q=decode.query_offsets,
            cu_seq_lens_kv=decode.kv_offsets,
            alibi_slope=None,
            attn_bias=None,
            max_seq_len_q=query_length,
            max_seq_len_kv=decode.kv_length,
            softmax_scale=self.scale,
            is_causal=True,
            compute_dtype=self.prefill_compute_dtype,
            return_lse=False,
            block_tables=block_tables,
        )
        if query_length != depth:
            output[:tokens].unflatten(0, (-1, depth)).copy_(
                attn_out.unflatten(0, (-1, query_length))[:, -depth:]
            )
        if isinstance(decode, _RaggedPackedSuffixContext):
            active = decode.active_rows[:, None, None, None]
            output[:tokens].unflatten(0, (decode.requests, depth)).masked_fill_(~active, 0)
        output[tokens:].zero_()
        return output
