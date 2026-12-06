# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Score Beam continuations with native single-request model geometry."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, overload

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm_mlu.model_executor.models.sp_utils import set_sp_forward_context
from vllm_mlu.v1.attention.backends.utils import MLUInferMode
from vllm_mlu.v1.worker.gpu.attn_utils import build_attn_metadata

from vllm_gr.v1.attention.backends.beam_attn_mlu import (
    MLULongPagedTailKVPool,
    MLUPackedBeamKVPool,
    MLUPagedBeamKVPool,
    MLURaggedPackedBeamKVPool,
)

if TYPE_CHECKING:
    from typing import Any

    from vllm.config import VllmConfig
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.kv_cache_interface import KVCacheSpec

    from vllm_gr.config import GRConfig

    from .model_runner import MLUGRModelRunner
    from .streaming_head import CompactBeamScores, MLUConstrainedProjection


_MAX_WIDE_PAGED_SCORE_TOKENS = 64
_MAX_STANDARD_PACKED_SCORE_TOKENS = 160
_MAX_SHORT_QUERY_SCORE_TOKENS = 191
_MAX_WIDE_PACKED_SCORE_TOKENS = 511
_MAX_LONG_PACKED_REQUESTS = 8
_PACKED_TILE_TOKENS = 2048
_RAGGED_SCORE_WIDTH = 4
_MAX_RAGGED_SCORE_TOKENS = 64
# Up to four prompts, each with both suffix depths, can need exact replay
# in a single batch. Packed waves do not consume entries in this cache.
_MAX_NATIVE_GRAPH_LENGTHS = 8
_LONG_TAIL_PROMPT_LENGTH = 1024
# At this native geometry, BF16 prefix Q/K/V before the last 32 prompt
# positions are independent of the continuation. Recompute the final tile.
_LONG_TAIL_SHARED_LENGTH = _LONG_TAIL_PROMPT_LENGTH - 32
_LONG_TAIL_QUERY_HEADS = 16
# Keeping 160 real prefix queries before the private tile reproduces the
# native FlashAttention outputs on the qualified prompt and suffix shapes.
_LONG_TAIL_RETAINED_QUERY_ROWS = 160
_LONG_TAIL_MAX_LENGTH = _LONG_TAIL_PROMPT_LENGTH + 2
_LONG_TAIL_WAVE_ROWS = 16
_LONG_TAIL_COMPACT_WAVE_ROWS = 32
_LONG_TAIL_PAGED_WAVE_ROWS = 64
_LONG_TAIL_TILE_TOKENS = _LONG_TAIL_MAX_LENGTH * _LONG_TAIL_PAGED_WAVE_ROWS


@dataclass(slots=True)
class _ColdPrefillBuffers:
    positions: torch.Tensor
    token_ids: torch.Tensor | None
    slots: dict[str, torch.Tensor]
    attention: dict[str, Any]
    pages: int


def uses_native_decode(width: int) -> bool:
    """The wide eager profiles use single-request BF16 geometry."""
    return width in (32, 128)


def supports_long_shared_tail(
    gr: GRConfig,
    config: VllmConfig,
    block_size: int,
    device: torch.device,
) -> bool:
    """Admit the qualified MLU580 OneRec BF16 long-Decode geometry."""
    return (
        gr.deployment.mlu_paged_decode
        and gr.beam_max_width == 128
        and config.model_config.max_model_len >= _LONG_TAIL_MAX_LENGTH
        and supports_onerec_bf16_decode(gr, config, block_size, device)
    )


def supports_onerec_bf16_decode(
    gr: GRConfig,
    config: VllmConfig,
    block_size: int,
    device: torch.device,
    *,
    allow_graph: bool = False,
) -> bool:
    """Check the device and model geometry shared by OneRec Decode paths."""
    if block_size != 16:
        return False
    model = config.model_config
    hf = model.hf_config
    parallel = config.parallel_config
    return (
        not gr.deployment.mlu_streaming_head
        and (allow_graph or not gr.beam_graph_enabled)
        and config.cache_config.cache_dtype in ("auto", "bfloat16")
        and config.lora_config is None
        and model.dtype == torch.bfloat16
        and model.quantization is None
        and parallel.tensor_parallel_size == parallel.pipeline_parallel_size == 1
        and hf.model_type == "qwen3"
        and (
            hf.hidden_size,
            hf.num_hidden_layers,
            hf.num_attention_heads,
            hf.num_key_value_heads,
            getattr(hf, "head_dim", None),
        )
        == (2048, 28, _LONG_TAIL_QUERY_HEADS, 8, 128)
        and torch.mlu.get_device_name(device).startswith("MLU580")
    )


def _packed_score_limit(num_heads: int, num_kv_heads: int, head_size: int) -> int:
    # The long-span dispatch is qualified for the OneRec/Qwen3-0.6B head shape.
    # Native prefix activations can vary with the seed continuation starting
    # at a score length of 512, so replay uses the exact native geometry there.
    if (num_heads, num_kv_heads, head_size) == (16, 8, 128):
        return _MAX_WIDE_PACKED_SCORE_TOKENS
    return _MAX_STANDARD_PACKED_SCORE_TOKENS


def _packed_tile_tokens(length: int) -> int:
    """Preserve eight continuations per long wave without growing short pools."""
    return max(_PACKED_TILE_TOKENS, length * _MAX_LONG_PACKED_REQUESTS)


def _packed_waves(
    items: list[int], active_counts: tuple[int, ...], capacity: int
) -> Iterator[tuple[tuple[int, int, int], ...]]:
    """Assign wave rows across prompts with identical native dense geometry."""
    offsets = dict.fromkeys(items, 0)
    while offsets:
        groups = []
        remaining = capacity
        unfinished = {}
        for position, (item, start) in enumerate(offsets.items()):
            quota = max(1, remaining // (len(offsets) - position))
            stop = min(start + min(quota, remaining), active_counts[item])
            if stop > start:
                groups.append((item, start, stop))
                remaining -= stop - start
            if stop < active_counts[item]:
                unfinished[item] = stop
        yield tuple(groups)
        offsets = unfinished


class MLUNativeBeamDecode:
    """Replay each continuation using the native cold Prefill kernel geometry.

    On MLU, changing the number of physical Beam rows changes the BF16 model
    and projection kernels. A prefix-cache hit also changes the native Attention
    kernel. Use the cold full-prompt reference for stable scoring across cache
    modes. Keep the scratch KV, prefixes and full-vocabulary logits on device.
    """

    DECODE_MODE = "native_replay"

    @staticmethod
    def estimate_device_bytes(specs: Mapping[str, KVCacheSpec], max_length: int) -> int:
        return sum(
            ((max_length + spec.block_size - 1) // spec.block_size) * spec.page_size_bytes
            for spec in specs.values()
        )

    @staticmethod
    def estimate_long_tail_device_bytes(specs: Mapping[str, KVCacheSpec]) -> int:
        return MLULongPagedTailKVPool.estimate_device_bytes(
            specs,
            _LONG_TAIL_SHARED_LENGTH,
            _LONG_TAIL_TILE_TOKENS,
            full_query_heads=_LONG_TAIL_QUERY_HEADS,
            retained_prefix_queries=_LONG_TAIL_RETAINED_QUERY_ROWS,
        )

    def __init__(self, layers: Mapping[str, Attention], block_size: int, max_length: int) -> None:
        self._layers = layers
        self._block_size = block_size
        self._max_length = max_length
        capacity = (max_length + block_size - 1) // block_size
        self._scratch = {
            name: layer.kv_cache.new_empty((capacity, *layer.kv_cache.shape[1:]))
            for name, layer in layers.items()
        }
        self._cold_graph_buffers: OrderedDict[int, _ColdPrefillBuffers] = OrderedDict()
        self.long_shared_tail_enabled = False
        self._long_tail: MLULongPagedTailKVPool | None = None

    @property
    def device_bytes(self) -> int:
        tail_bytes = self._long_tail.device_bytes if self._long_tail is not None else 0
        return sum(cache.nbytes for cache in self._scratch.values()) + tail_bytes

    def _prefix_caches(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Expose the native layout after a cold reference forward."""
        return {
            name: layer.impl.get_beam_prefix_cache(layer, self._scratch[name])
            for name, layer in self._layers.items()
        }

    def score(
        self,
        runner: MLUGRModelRunner,
        prompt: torch.Tensor,
        prefixes: torch.Tensor,
        width: int,
    ) -> torch.Tensor:
        if (
            width == 128
            and self.long_shared_tail_enabled
            and prompt.numel() == _LONG_TAIL_PROMPT_LENGTH
            and prefixes.shape[1] in (1, 2)
            and 1 < prefixes.shape[0] <= width
            and prompt.numel() + prefixes.shape[1] <= self._max_length
        ):
            return self._score_long_shared_tail(runner, prompt, prefixes, width)

        output = torch.zeros((width, runner.vocab_size), dtype=runner.dtype, device=runner.device)
        self._score_into(runner, prompt, prefixes, output)
        return output

    def score_serial_batch(
        self,
        runner: MLUGRModelRunner,
        prompts: tuple[torch.Tensor, ...],
        prefixes: torch.Tensor,
        active_counts: tuple[int, ...],
    ) -> torch.Tensor:
        """Replay requests in caller order, with one scratch KV cache for the batch."""
        batch, width, _ = prefixes.shape
        if (
            not batch
            or len(prompts) != batch
            or len(active_counts) != batch
            or any(not 1 <= count <= width for count in active_counts)
        ):
            raise ValueError("Invalid MLU serial Beam replay geometry")
        outputs = torch.zeros(
            (batch, width, runner.vocab_size), dtype=runner.dtype, device=runner.device
        )
        for prompt, rows, count, target in zip(
            prompts, prefixes, active_counts, outputs, strict=True
        ):
            self._score_into(runner, prompt, rows[:count], target)
        return outputs.flatten(0, 1)

    def _score_into(
        self,
        runner: MLUGRModelRunner,
        prompt: torch.Tensor,
        prefixes: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        prompt_length = prompt.numel()
        depth = prefixes.shape[1]
        length = prompt_length + depth
        if (
            not 1 <= prefixes.shape[0] <= output.shape[0]
            or not 1 <= prompt_length <= length <= self._max_length
        ):
            raise ValueError("Invalid MLU native Beam replay geometry")

        graph = runner._gr_decode_graph if depth and prefixes.shape[0] > 1 else None
        with self._cold_prefill(runner, length, cache_for_graph=graph is not None) as positions:
            token_ids = (
                torch.empty_like(positions)
                if graph is None
                else self._cold_graph_buffers[length].token_ids
            )
            assert token_ids is not None
            token_ids[:prompt_length].copy_(prompt)
            for index, prefix in enumerate(prefixes):
                if depth:
                    token_ids[prompt_length:].copy_(prefix)
                if graph is None:
                    hidden = runner.model(input_ids=token_ids, positions=positions)
                else:
                    hidden = graph.run_native_scoring(runner.model, token_ids, positions)
                output[index : index + 1].copy_(runner.model.compute_logits(hidden[-1:]))

    def _score_long_shared_tail(
        self,
        runner: MLUGRModelRunner,
        prompt: torch.Tensor,
        prefixes: torch.Tensor,
        width: int,
    ) -> torch.Tensor:
        """Reuse the stable prefix and score each wave's private BF16 tail."""
        pool = self._long_tail
        if pool is None:
            pool = self._long_tail = MLULongPagedTailKVPool(
                self._layers,
                max_prompt_length=_LONG_TAIL_SHARED_LENGTH,
                tile_tokens=_LONG_TAIL_TILE_TOKENS,
                full_query_heads=_LONG_TAIL_QUERY_HEADS,
                retained_prefix_queries=_LONG_TAIL_RETAINED_QUERY_ROWS,
            )
        count, depth = prefixes.shape
        length = prompt.numel() + depth
        tail_length = length - _LONG_TAIL_SHARED_LENGTH
        # Complete 32- and 64-Beam waves have enough real rows to use the
        # same BF16 down-projection arithmetic as the native long sequence.
        wave_rows = _LONG_TAIL_WAVE_ROWS
        budget = runner.vllm_config.scheduler_config.max_num_batched_tokens
        if count == width:
            if _LONG_TAIL_PAGED_WAVE_ROWS * tail_length <= budget:
                wave_rows = _LONG_TAIL_PAGED_WAVE_ROWS
            elif _LONG_TAIL_COMPACT_WAVE_ROWS * tail_length <= budget:
                wave_rows = _LONG_TAIL_COMPACT_WAVE_ROWS
        compact = wave_rows != _LONG_TAIL_WAVE_ROWS
        model_rows = wave_rows * tail_length if compact else length
        head_rows = wave_rows if wave_rows == _LONG_TAIL_PAGED_WAVE_ROWS else _LONG_TAIL_WAVE_ROWS
        output = torch.zeros((width, runner.vocab_size), dtype=runner.dtype, device=runner.device)
        seed = torch.cat((prompt, prefixes[0])).to(torch.int32)
        tail_positions = torch.arange(
            _LONG_TAIL_SHARED_LENGTH, length, dtype=torch.int32, device=runner.device
        )
        token_ids = torch.empty(model_rows, dtype=torch.int32, device=runner.device)
        positions = torch.empty_like(token_ids)
        try:
            with (
                self._cold_prefill(runner, length) as seed_positions,
                pool.capture_reference(_LONG_TAIL_SHARED_LENGTH),
            ):
                runner.model(input_ids=seed, positions=seed_positions)
            for start in range(0, count, wave_rows):
                group = prefixes[start : start + wave_rows]
                rows = group.shape[0]
                tokens = rows * tail_length
                if not compact:
                    token_ids.zero_()
                    positions.zero_()
                tail_ids = token_ids[:tokens].view(rows, tail_length)
                tail_ids[:, :-depth].copy_(prompt[_LONG_TAIL_SHARED_LENGTH:])
                tail_ids[:, -depth:].copy_(group)
                positions[:tokens].view(rows, tail_length).copy_(tail_positions)
                with (
                    pool.decode_suffix(
                        _LONG_TAIL_SHARED_LENGTH, tail_length, rows, full_query=True
                    ),
                    set_forward_context(
                        None,
                        runner.vllm_config,
                        num_tokens=model_rows,
                        cudagraph_runtime_mode=CUDAGraphMode.NONE,
                        batch_descriptor=BatchDescriptor(num_tokens=model_rows),
                        slot_mapping={},
                    ),
                    set_sp_forward_context(
                        None, runner.vllm_config, model_rows, clear_sp_context=True
                    ),
                ):
                    hidden = runner.model(input_ids=token_ids, positions=positions)
                last = hidden[tail_length - 1 : tokens : tail_length].contiguous()
                for head_start in range(0, rows, head_rows):
                    head_end = min(head_start + head_rows, rows)
                    output[start + head_start : start + head_end].copy_(
                        runner.model.compute_logits(last[head_start:head_end])
                    )
        finally:
            pool.reset()
        return output

    def _build_cold_prefill(
        self, runner: MLUGRModelRunner, length: int, *, cache_for_graph: bool
    ) -> _ColdPrefillBuffers:
        device = runner.device
        positions = torch.arange(length, dtype=torch.int32, device=device)
        slots = positions.to(torch.int64)
        query_offsets = torch.tensor([0, length], dtype=torch.int32)
        query_offsets_device = query_offsets.to(device)
        seq_lens = torch.tensor([length], dtype=torch.int32)
        pages = (length + self._block_size - 1) // self._block_size
        block_table = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
        attention = build_attn_metadata(
            attn_groups=runner.attn_groups,
            num_reqs=1,
            num_tokens=length,
            query_start_loc_gpu=query_offsets_device,
            query_start_loc_cpu=query_offsets,
            max_query_len=length,
            seq_lens=seq_lens.to(device),
            max_seq_len=length,
            block_tables=(block_table,),
            slot_mappings=slots.unsqueeze(0),
            kv_cache_config=runner.kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens,
            positions=positions,
            is_prefilling=torch.tensor([True]),
            seq_start_loc=query_offsets_device,
            infer_mode=MLUInferMode.PREFILL_ONLY,
        )
        token_ids = torch.empty_like(positions) if cache_for_graph else None
        return _ColdPrefillBuffers(
            positions, token_ids, dict.fromkeys(self._layers, slots), attention, pages
        )

    @contextmanager
    def _cold_prefill(
        self, runner: MLUGRModelRunner, length: int, *, cache_for_graph: bool = False
    ) -> Iterator[torch.Tensor]:
        if not cache_for_graph:
            buffers = self._build_cold_prefill(runner, length, cache_for_graph=False)
        else:
            # These buffers describe a single cold sequence backed by this
            # pool's scratch pages. Keep the exact native metadata address
            # stable across graph replay without touching scheduler KV.
            buffers = self._cold_graph_buffers.get(length)
            if buffers is None:
                buffers = self._build_cold_prefill(runner, length, cache_for_graph=True)
                if len(self._cold_graph_buffers) == _MAX_NATIVE_GRAPH_LENGTHS:
                    self._cold_graph_buffers.popitem(last=False)
                self._cold_graph_buffers[length] = buffers
            self._cold_graph_buffers.move_to_end(length)
        native = {name: layer.kv_cache for name, layer in self._layers.items()}
        try:
            for name, layer in self._layers.items():
                layer.kv_cache = self._scratch[name][: buffers.pages]
            with (
                set_forward_context(
                    buffers.attention,
                    runner.vllm_config,
                    num_tokens=length,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    batch_descriptor=BatchDescriptor(num_tokens=length),
                    slot_mapping=buffers.slots,
                ),
                set_sp_forward_context(
                    buffers.attention,
                    runner.vllm_config,
                    length,
                    positions=buffers.positions,
                    model=runner.model,
                ),
            ):
                yield buffers.positions
        finally:
            for name, layer in self._layers.items():
                layer.kv_cache = native[name]


class MLUWidePagedBeamDecode(MLUNativeBeamDecode):
    """Batch live suffixes in the cold reference's dense projection shape."""

    DECODE_MODE = "wide_paged"

    @staticmethod
    def estimate_wide_device_bytes(
        specs: Mapping[str, KVCacheSpec], width: int, max_length: int, num_attention_heads: int
    ) -> int:
        spec = next(iter(specs.values()))
        paged_length = min(max_length, _MAX_WIDE_PAGED_SCORE_TOKENS)
        packed_length = min(
            max_length, _packed_score_limit(num_attention_heads, spec.num_kv_heads, spec.head_size)
        )
        total = MLUNativeBeamDecode.estimate_device_bytes(
            specs, max_length
        ) + MLUPagedBeamKVPool.estimate_device_bytes(
            specs, min(width, paged_length), paged_length, retain_suffix=False
        )
        if packed_length > paged_length:
            total += MLUPackedBeamKVPool.estimate_device_bytes(
                specs,
                packed_length,
                _packed_tile_tokens(packed_length),
                full_query_heads=num_attention_heads
                if packed_length > _MAX_SHORT_QUERY_SCORE_TOKENS
                else 0,
            )
        return total

    def __init__(
        self,
        layers: Mapping[str, Attention],
        block_size: int,
        max_length: int,
        width: int,
        num_attention_heads: int,
    ) -> None:
        super().__init__(layers, block_size, max_length)
        paged_length = min(max_length, _MAX_WIDE_PAGED_SCORE_TOKENS)
        self._paged = MLUPagedBeamKVPool(
            layers, min(width, paged_length), max_prompt_length=paged_length, retain_suffix=False
        )
        impl = next(iter(layers.values())).impl
        self._packed_score_limit = _packed_score_limit(
            num_attention_heads, impl.num_kv_heads, impl.head_size
        )
        packed_length = min(max_length, self._packed_score_limit)
        self._packed = (
            MLUPackedBeamKVPool(
                layers,
                max_prompt_length=packed_length,
                tile_tokens=_packed_tile_tokens(packed_length),
                full_query_heads=num_attention_heads
                if packed_length > _MAX_SHORT_QUERY_SCORE_TOKENS
                else 0,
            )
            if packed_length > paged_length
            else None
        )

    @property
    def device_bytes(self) -> int:
        packed_bytes = self._packed.device_bytes if self._packed is not None else 0
        return super().device_bytes + self._paged.device_bytes + packed_bytes

    @overload
    def score(
        self,
        runner: MLUGRModelRunner,
        prompt: torch.Tensor,
        prefixes: torch.Tensor,
        width: int,
        *,
        scorer: None = None,
    ) -> torch.Tensor: ...

    @overload
    def score(
        self,
        runner: MLUGRModelRunner,
        prompt: torch.Tensor,
        prefixes: torch.Tensor,
        width: int,
        *,
        scorer: MLUConstrainedProjection | None,
    ) -> torch.Tensor | CompactBeamScores: ...

    def score(
        self,
        runner: MLUGRModelRunner,
        prompt: torch.Tensor,
        prefixes: torch.Tensor,
        width: int,
        *,
        scorer: MLUConstrainedProjection | None = None,
    ) -> torch.Tensor | CompactBeamScores:
        count, depth = prefixes.shape
        prompt_length = prompt.numel()
        length = prompt_length + depth
        if depth == 0 or count == 1 or length > self._packed_score_limit:
            return super().score(runner, prompt, prefixes, width)
        if not 1 <= count <= width or depth not in (1, 2) or length > self._max_length:
            raise ValueError("Invalid MLU wide paged Beam geometry")

        capacity = min(count, length // depth)
        full_query = length > _MAX_SHORT_QUERY_SCORE_TOKENS
        if length <= _MAX_WIDE_PAGED_SCORE_TOKENS:
            pool: MLUPagedBeamKVPool | MLUPackedBeamKVPool = self._paged
        else:
            # Use native packed attention when the paged kernel's long-span
            # arithmetic differs from the BF16 cold reference.
            assert self._packed is not None
            pool = self._packed
            capacity = min(capacity, _packed_tile_tokens(length) // length)
            if length > _MAX_STANDARD_PACKED_SCORE_TOKENS:
                # The long-span BF16 kernel can change arithmetic with short
                # queries or larger request groups, even on the same Q/K/V.
                capacity = min(capacity, _MAX_LONG_PACKED_REQUESTS)

        # Seed the cache at this stage's native P+d shape. Future suffix tokens
        # cannot change prefix activations under the native causal mask.
        with self._cold_prefill(runner, length) as positions:
            runner.model(input_ids=torch.cat((prompt, prefixes[0])), positions=positions)

        device = runner.device
        pages = (prompt_length + self._block_size - 1) // self._block_size
        block_ids = torch.arange(pages, dtype=torch.int32, device=device)
        positions = torch.zeros(length, dtype=torch.int32, device=device)
        positions[: capacity * depth].view(capacity, depth).copy_(
            torch.arange(prompt_length, length, dtype=torch.int32, device=device)
        )
        token_ids = torch.zeros(length, dtype=torch.int32, device=device)
        logits = (
            torch.zeros((width, runner.vocab_size), dtype=runner.dtype, device=device)
            if scorer is None
            else None
        )
        try:
            pool.prepare_prompt(block_ids, prompt_length, source_caches=self._prefix_caches())
            for start in range(0, count, capacity):
                group = prefixes[start : start + capacity]
                rows = group.size(0)
                tokens = rows * depth
                token_ids[:tokens].copy_(group.flatten())
                decode = (
                    pool.decode_suffix(prompt_length, depth, rows, full_query=full_query)
                    if isinstance(pool, MLUPackedBeamKVPool)
                    else pool.decode_suffix(prompt_length, depth, rows)
                )
                # Padding preserves the dense kernels' single-request P+d
                # physical token count independently of the Attention shape.
                with (
                    decode,
                    set_forward_context(
                        None,
                        runner.vllm_config,
                        num_tokens=length,
                        cudagraph_runtime_mode=CUDAGraphMode.NONE,
                        batch_descriptor=BatchDescriptor(num_tokens=length),
                        slot_mapping={},
                    ),
                    set_sp_forward_context(None, runner.vllm_config, length, clear_sp_context=True),
                ):
                    graph = runner._gr_decode_graph
                    if graph is None:
                        hidden = runner.model(input_ids=token_ids, positions=positions)
                    else:
                        hidden = graph.run_scoring(
                            ("wide", id(pool), prompt_length, depth, rows, full_query),
                            runner.model,
                            token_ids,
                            positions,
                            generation=(
                                runner._gr_owner.last_stage.owner_generation
                                if runner._gr_owner is not None
                                else None
                            ),
                        )
                last = hidden[depth - 1 : tokens : depth].contiguous()
                if scorer is None:
                    assert logits is not None
                    logits[start : start + rows].copy_(runner.model.compute_logits(last))
                else:
                    scorer.store(last, ((0, start, start + rows),))
        finally:
            pool.reset()
        if scorer is not None:
            return scorer.output()
        assert logits is not None
        return logits


class MLUBatchedNativeBeamDecode(MLUNativeBeamDecode):
    """Seed each prompt's native BF16 prefix, then score the suffixes together."""

    DECODE_MODE = "batched_native"

    @staticmethod
    def estimate_batched_device_bytes(
        specs: Mapping[str, KVCacheSpec],
        width: int,
        max_batch: int,
        max_length: int,
        *,
        num_attention_heads: int = 0,
    ) -> int:
        packed_length = min(max_length, _MAX_STANDARD_PACKED_SCORE_TOKENS)
        if max_length > packed_length and num_attention_heads == 16:
            spec = next(iter(specs.values()))
            packed_length = min(
                max_length,
                _packed_score_limit(num_attention_heads, spec.num_kv_heads, spec.head_size),
            )
        return MLUNativeBeamDecode.estimate_device_bytes(
            specs, max_length
        ) + MLURaggedPackedBeamKVPool.estimate_device_bytes(
            specs,
            width,
            max_batch,
            packed_length,
            tile_tokens=_packed_tile_tokens(packed_length),
            full_query_heads=num_attention_heads
            if packed_length > _MAX_SHORT_QUERY_SCORE_TOKENS
            else 0,
        )

    def __init__(
        self,
        layers: Mapping[str, Attention],
        block_size: int,
        max_length: int,
        width: int,
        max_batch: int,
        *,
        num_attention_heads: int = 0,
    ) -> None:
        super().__init__(layers, block_size, max_length)
        impl = next(iter(layers.values())).impl
        self._packed_score_limit = _packed_score_limit(
            num_attention_heads, impl.num_kv_heads, impl.head_size
        )
        packed_length = min(max_length, self._packed_score_limit)
        self._packed = MLURaggedPackedBeamKVPool(
            layers,
            width,
            max_batch,
            max_prompt_length=packed_length,
            tile_tokens=_packed_tile_tokens(packed_length),
            full_query_heads=num_attention_heads
            if packed_length > _MAX_SHORT_QUERY_SCORE_TOKENS
            else 0,
        )

    @property
    def device_bytes(self) -> int:
        return super().device_bytes + self._packed.device_bytes

    def score_batch(
        self,
        runner: MLUGRModelRunner,
        prompts: tuple[torch.Tensor, ...],
        prefixes: torch.Tensor,
        active_rows: torch.Tensor,
        active_counts: tuple[int, ...],
        *,
        scorer: MLUConstrainedProjection | None = None,
    ) -> torch.Tensor | CompactBeamScores:
        batch, width, depth = prefixes.shape
        prompt_lengths = tuple(prompt.numel() for prompt in prompts)
        if (
            not batch
            or not batch == len(prompts) == len(active_counts)
            or depth not in (1, 2)
            or not all(prompt_lengths)
            or any(not 1 <= count <= width for count in active_counts)
            or active_rows.shape != (batch * width,)
            or max(prompt_lengths) + depth > self._max_length
        ):
            raise ValueError("Invalid MLU batched native Beam geometry")

        max_dense_tokens = max(max(prompt_lengths) + depth, batch * width * depth)
        ragged = (
            width == _RAGGED_SCORE_WIDTH
            and max_dense_tokens <= _MAX_RAGGED_SCORE_TOKENS
            and width * sum(length + depth for length in prompt_lengths) <= _PACKED_TILE_TOKENS
        )
        if ragged or max(prompt_lengths) + depth > self._packed_score_limit:
            # Keep the stage's representation uniform when any member needs
            # the native logits fallback.
            scorer = None
        prompt_slots = list(range(batch))
        if not ragged:
            # Native dense geometry remains per length. Map those prefixes
            # into canonical slots so a permutation of the incoming requests
            # can replay the same packed graph without changing result order.
            for slot, item in enumerate(sorted(prompt_slots, key=prompt_lengths.__getitem__)):
                prompt_slots[item] = slot
        sizes: dict[int, list[int]] = {}
        fallback = []
        active_rows = active_rows.view(batch, width)
        packed = self._packed
        try:
            for item, (prompt, row) in enumerate(zip(prompts, prefixes, strict=True)):
                prompt_length = prompt_lengths[item]
                length = prompt_length + depth
                if length > self._packed_score_limit:
                    fallback.append(item)
                    continue
                # Capture a native prefix at this stage's P+d shape. The
                # first suffix supplies that shape while causality keeps the
                # prefix independent of the chosen continuation.
                tokens = torch.cat((prompt, row[0]))
                with self._cold_prefill(runner, length) as positions:
                    runner.model(input_ids=tokens, positions=positions)
                packed.copy_prompt(prompt_slots[item], prompt_length, self._prefix_caches())
                sizes.setdefault(length, []).append(item)
            if ragged:
                # Preserve the previously qualified short, unequal-length W4 batch.
                groups = tuple((item, 0, width) for item in range(batch))
                ragged_logits = self._score_wave(
                    runner,
                    prefixes,
                    active_rows,
                    prompt_lengths,
                    groups,
                    max_dense_tokens,
                    prompt_slots=prompt_slots,
                )
                assert ragged_logits is not None
                return ragged_logits
            scores = (
                torch.zeros(
                    (batch, width, runner.vocab_size), dtype=runner.dtype, device=runner.device
                )
                if scorer is None
                else None
            )
            for item in fallback:
                assert scores is not None
                scores[item].copy_(
                    super().score(
                        runner, prompts[item], prefixes[item, : active_counts[item]], width
                    )
                )
            for length, items in sizes.items():
                # Different P+d shapes can select different BF16 dense kernels.
                # Use the native dense extent for each group of matching lengths.
                capacity = min(length // depth, _packed_tile_tokens(length) // length)
                if length > _MAX_STANDARD_PACKED_SCORE_TOKENS:
                    capacity = min(capacity, _MAX_LONG_PACKED_REQUESTS)
                for groups in _packed_waves(items, active_counts, capacity):
                    logits = self._score_wave(
                        runner,
                        prefixes,
                        active_rows,
                        prompt_lengths,
                        groups,
                        length,
                        prompt_slots=prompt_slots,
                        scorer=scorer,
                    )
                    if scorer is not None:
                        continue
                    assert scores is not None and logits is not None
                    offset = 0
                    for item, start, stop in groups:
                        end = offset + stop - start
                        scores[item, start:stop].copy_(logits[offset:end])
                        offset = end
            if scorer is not None:
                return scorer.output()
            assert scores is not None
            return scores.flatten(0, 1)
        finally:
            packed.reset()

    def _score_wave(
        self,
        runner: MLUGRModelRunner,
        prefixes: torch.Tensor,
        active_rows: torch.Tensor,
        prompt_lengths: tuple[int, ...],
        groups: tuple[tuple[int, int, int], ...],
        dense_tokens: int,
        *,
        prompt_slots: list[int],
        scorer: MLUConstrainedProjection | None = None,
    ) -> torch.Tensor | None:
        depth = prefixes.shape[2]
        packed = self._packed
        token_ids = torch.zeros(dense_tokens, dtype=torch.int32, device=runner.device)
        positions = torch.zeros_like(token_ids)
        steps = torch.arange(depth, dtype=torch.int32, device=runner.device)
        active = []
        token_count = 0
        for item, start, stop in groups:
            count = stop - start
            end = token_count + count * depth
            token_ids[token_count:end].view(count, depth).copy_(prefixes[item, start:stop])
            positions[token_count:end].view(count, depth).copy_(steps + prompt_lengths[item])
            active.append(active_rows[item, start:stop])
            token_count = end
        layout = tuple((prompt_slots[item], stop - start) for item, start, stop in groups)
        full_query = dense_tokens > _MAX_SHORT_QUERY_SCORE_TOKENS
        with (
            packed.decode_wave(layout, depth, torch.cat(active), full_query=full_query),
            set_forward_context(
                None,
                runner.vllm_config,
                num_tokens=dense_tokens,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                batch_descriptor=BatchDescriptor(num_tokens=dense_tokens),
                slot_mapping={},
            ),
            set_sp_forward_context(None, runner.vllm_config, dense_tokens, clear_sp_context=True),
        ):
            graph = runner._gr_decode_graph
            if graph is None:
                hidden = runner.model(input_ids=token_ids, positions=positions)
            else:
                geometry = tuple(
                    (prompt_slots[item], prompt_lengths[item], stop - start)
                    for item, start, stop in groups
                )
                hidden = graph.run_scoring(
                    ("batch", id(packed), geometry, depth, dense_tokens, full_query),
                    runner.model,
                    token_ids,
                    positions,
                    generation=(
                        runner._gr_owner.last_stage.owner_generation
                        if runner._gr_owner is not None
                        else None
                    ),
                )
        last = hidden[depth - 1 : token_count : depth].contiguous()
        if scorer is not None:
            scorer.store(last, groups)
            return None
        return runner.model.compute_logits(last)
