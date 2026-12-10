# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Stage execution on the Cambricon ModelRunner V2."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm_mlu.model_executor.models.sp_utils import set_sp_forward_context
from vllm_mlu.v1.worker.gpu.model_runner import MLUModelRunner

from vllm_gr.config import GRConfig
from vllm_gr.config.models import (
    CONSTRAINT_TABLE_MAX_DECODE_STEPS,
    ConstraintMode,
    configured_constraint_mode,
)
from vllm_gr.constraints.mlu_backend import MLUConstraintBackend
from vllm_gr.constraints.versioned_table import current_backend
from vllm_gr.platforms import fence_attention_selection_cache
from vllm_gr.platforms.mlu.platform import requires_native_beam_replay
from vllm_gr.v1.attention.backends.beam_attn_mlu import MLUPagedBeamKVPool
from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchFailure,
    BeamBatchOutput,
    BeamBatchResult,
    BeamOutputSequence,
    BeamRequestOutput,
)
from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_OUTPUT_ATTR,
    GR_RETIRE_RESULT_ATTR,
    GR_WORKER_RESULT_ATTR,
    GRDispatchSession,
    GRRetireMetadata,
    GRRetireResult,
    GRStageKind,
    GRStageMetadata,
    GRWorkerResult,
    validate_dispatch,
    validate_dispatch_session,
)
from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
from vllm_gr.v1.worker.gr_execution import (
    _NOT_A_STAGE_FRAME,
    _dispatch_retirement_frame,
    _dispatch_stage_frame,
)
from vllm_gr.v1.worker.model_runner_patch import (
    close_constraint_backend,
    make_load_model_with_constraint_backend,
)
from vllm_gr.v1.worker.runner import sample_gr_tokens

from .beam_state import MLUBeamState
from .compact_ffn_down import CompactFFNDownInvariant
from .compact_rms_norm import preserve_compact_rms_norm
from .decode_graph import MLUBeamDecodeGraph
from .native_decode import (
    MLUBatchedNativeBeamDecode,
    MLUNativeBeamDecode,
    MLUWidePagedBeamDecode,
    supports_long_shared_tail,
    uses_native_decode,
)
from .parent_kv import (
    GROUPED_ONLY_PARENT_KV_WIDTHS,
    MLUGroupedParentKVSession,
    MLUParentKVPool,
    MLUParentKVSession,
    parent_kv_batch_sizes,
    supports_compact_onerec_first_decode,
    supports_qwen3_parent_kv,
)
from .prefill_graph import MLUBeamPrefillGraph
from .streaming_head import (
    VOCAB_TILE_ELEMENTS,
    CompactBeamScores,
    MLUConstrainedProjection,
    eligible_streaming_head,
)

if TYPE_CHECKING:
    from torch import nn

    from vllm_gr.v1.attention.backends.beam_attn_mlu import MLUBeamKVPool

logger = init_logger(__name__)


@dataclass(slots=True)
class _BeamOwner:
    dispatch: GRDispatchSession
    last_stage: GRStageMetadata
    state: MLUBeamState
    prompt_blocks: tuple[torch.Tensor, ...]
    protocol_version: int
    native_prompts: tuple[torch.Tensor, ...] = ()
    logits: torch.Tensor | CompactBeamScores | None = None
    terminal: bool = False
    parent_kv: MLUParentKVSession | MLUGroupedParentKVSession | None = None
    parent_prompt_pages: tuple[tuple[int, ...], ...] | None = None


def _stage_output(
    stage: GRStageMetadata,
    produced: int,
    finished: bool,
    terminal_result: BeamBatchResult | None,
) -> ModelRunnerOutput:
    request_ids = stage.request_ids
    output = ModelRunnerOutput(
        list(request_ids),
        {request_id: index for index, request_id in enumerate(request_ids)},
        [[0] if produced else [] for _ in request_ids],
    )
    receipt = GRWorkerResult(
        stage.session_id,
        stage.dispatch_id,
        stage.stage_index,
        produced,
        stage.output_device_state,
        finished,
        terminal_result,
        owner_generation=stage.owner_generation,
    )
    setattr(output, GR_WORKER_RESULT_ATTR, {stage.session_id: receipt})
    return output


def _terminal_result(
    protocol_version: int,
    stage: GRStageMetadata,
    result: tuple[tuple[BeamOutputSequence, ...], ...] | BeamBatchFailure,
) -> BeamBatchResult:
    if isinstance(result, BeamBatchFailure):
        return BeamBatchResult(protocol_version, stage.session_id, None, result)
    output = BeamBatchOutput(
        tuple(
            BeamRequestOutput(index, request_id, sequences)
            for index, (request_id, sequences) in enumerate(
                zip(stage.request_ids, result, strict=True)
            )
        )
    )
    return BeamBatchResult(protocol_version, stage.session_id, output, None)


class _AsyncMLUTerminalOutput(AsyncModelRunnerOutput):
    """Keep the packed device buffer live until the executor consumes its receipt."""

    def __init__(
        self,
        state: MLUBeamState,
        stage: GRStageMetadata,
        protocol_version: int,
        payload: torch.Tensor,
        limit: int,
        copy_stream: torch.mlu.Stream,
    ) -> None:
        self._state = state
        self._stage = stage
        self._protocol_version = protocol_version
        self._device_payload: torch.Tensor | None = payload
        self._limit = limit
        self._output: ModelRunnerOutput | None = None
        self._lock = Lock()
        self._host_payload = torch.empty_like(payload, device="cpu", pin_memory=True)
        self._copy_done = torch.mlu.Event(blocking=True)
        producing_stream = torch.mlu.current_stream(payload.device)
        with torch.mlu.stream(copy_stream):
            copy_stream.wait_stream(producing_stream)
            self._host_payload.copy_(payload, non_blocking=True)
            self._copy_done.record(copy_stream)

    def get_kv_connector_output(self) -> None:
        # GR rejects KV transfer at admission, so a terminal Beam has no connector output.
        return None

    def get_output(self) -> ModelRunnerOutput:
        with self._lock:
            if self._output is None:
                self._copy_done.synchronize()
                self._device_payload = None
                stage = self._stage
                result = self._state.unpack_terminal(
                    self._host_payload, self._limit, stage.output_options, item_index=0
                )
                terminal = _terminal_result(self._protocol_version, stage, result)
                produced = int(not isinstance(result, BeamBatchFailure))
                self._output = _stage_output(stage, produced, True, terminal)
            return self._output


class MLUGRModelRunner(MLUModelRunner):
    """Keep native Prefill and dispatch each GR Decode forward."""

    _gr_ready = False
    _gr_pending_stage_sample = False
    _gr_attention_execution: MLUBeamKVPool | MLUPagedBeamKVPool | MLUNativeBeamDecode | None = None
    _gr_decode_graph: MLUBeamDecodeGraph | None = None
    _gr_prefill_graph: MLUBeamPrefillGraph | None = None
    _gr_parent_kv: MLUParentKVPool | None = None
    _gr_parent_kv_budget_available = True
    _gr_align_catalog_vocab_window = False
    _gr_parent_kv_forwards = 0
    _gr_parent_kv_rows = 0
    _gr_parent_kv_inherited_rows = 0
    _gr_invariant_ffn_down_calls = 0
    _gr_invariant_ffn_down_flag_updates = 0
    _gr_owner: _BeamOwner | None = None
    _last_gr_retirement: GRRetireMetadata | None = None
    _gr_streaming_head_stages = 0
    _gr_streaming_head_projected_rows = 0
    _gr_streaming_head_fallbacks = 0
    _gr_streaming_head_max_tile_columns = 0
    _load_with_constraints = make_load_model_with_constraint_backend(
        MLUModelRunner.load_model,
        max_batch=None,
        prepare_backend=lambda runner, backend: runner._warmup_beam_selection(backend),
    )
    sample_tokens = sample_gr_tokens(MLUModelRunner.sample_tokens)

    def load_model(
        self,
        load_dummy_weights: bool = False,
        *args,
        model: nn.Module | None = None,
        **kwargs,
    ) -> None:
        gr = GRConfig.from_vllm_config(self.vllm_config)
        try:
            if gr.beam_max_width is None:
                super().load_model(load_dummy_weights, *args, model=model, **kwargs)
            else:
                self._load_with_constraints(load_dummy_weights, *args, model=model, **kwargs)
                self._gr_loaded_config = gr
        finally:
            fence_attention_selection_cache()

    @torch.inference_mode()
    def _warmup_beam_selection(self, backend) -> None:
        gr = GRConfig.from_vllm_config(self.vllm_config)
        assert gr.beam_max_width is not None
        width = min(gr.beam_max_width, backend.info.max_top_k)
        batch = max(gr.deployment.beam_batch_sizes)
        state = MLUBeamState(
            device=self.device,
            beam_width=width,
            temperature=0,
            trie_id=0 if backend.info.table_metadata.trie_count > 1 else None,
            batch_size=batch,
        )
        logits = torch.zeros((batch * width, self.vocab_size), device=self.device, dtype=self.dtype)
        for step in range(CONSTRAINT_TABLE_MAX_DECODE_STEPS):
            failure = state.advance(logits[:batch] if step == 0 else logits, backend, item_index=0)
            if failure is not None:
                raise RuntimeError(f"MLU Beam constraint warmup failed: {failure.message}")

    def initialize_kv_cache(self, *args, **kwargs) -> None:
        # Graphs borrow the native and parent KV storage from the previous binding.
        if self._gr_decode_graph is not None:
            self._gr_decode_graph.close()
            self._gr_decode_graph = None
        if self._gr_prefill_graph is not None:
            self._gr_prefill_graph.close()
            self._gr_prefill_graph = None
        self._gr_parent_kv = None
        self._gr_align_catalog_vocab_window = False
        super().initialize_kv_cache(*args, **kwargs)
        gr = GRConfig.from_vllm_config(self.vllm_config)
        if gr.beam_max_width is None:
            return
        from vllm.model_executor.layers.attention.attention import Attention

        from vllm_gr.v1.attention.backends.beam_attn_mlu import MLUBeamKVPool

        layers = {
            name: layer
            for name, layer in self.compilation_config.static_forward_context.items()
            if isinstance(layer, Attention)
        }
        if len(self.kv_cache_config.kv_cache_groups) != 1:
            raise RuntimeError("MLU Beam requires one uniform native KV cache group")
        spec = self.kv_cache_config.kv_cache_groups[0].kv_cache_spec
        block_size = spec.block_size
        if tuple(self.kernel_block_sizes) != (block_size,):
            raise RuntimeError("MLU Beam requires one native kernel block per scheduler block")
        max_batch = max(gr.deployment.beam_batch_sizes)
        native_replay = requires_native_beam_replay(
            gr.beam_max_width, max_batch, gr.beam_max_decode_steps, self.model_config.dtype
        )
        if native_replay:
            self._gr_attention_execution = MLUNativeBeamDecode(
                layers, block_size, self.model_config.max_model_len
            )
        elif max_batch > 1:
            self._gr_attention_execution = MLUBatchedNativeBeamDecode(
                layers,
                block_size,
                self.model_config.max_model_len,
                gr.beam_max_width,
                max_batch,
                num_attention_heads=self.model_config.get_num_attention_heads(self.parallel_config),
            )
        elif uses_native_decode(gr.beam_max_width) and gr.deployment.mlu_paged_decode:
            self._gr_attention_execution = MLUWidePagedBeamDecode(
                layers,
                block_size,
                self.model_config.max_model_len,
                gr.beam_max_width,
                self.model_config.get_num_attention_heads(self.parallel_config),
            )
        elif uses_native_decode(gr.beam_max_width):
            self._gr_attention_execution = MLUNativeBeamDecode(
                layers, block_size, self.model_config.max_model_len
            )
        elif gr.deployment.mlu_paged_decode:
            self._gr_attention_execution = MLUPagedBeamKVPool(
                layers, width=gr.beam_max_width, max_prompt_length=self.model_config.max_model_len
            )
        else:
            self._gr_attention_execution = MLUBeamKVPool(layers, width=gr.beam_max_width)
        if (
            not native_replay
            and gr.beam_max_width == 128
            and spec.dtype == torch.bfloat16
            and isinstance(self._gr_attention_execution, MLUNativeBeamDecode)
            and supports_long_shared_tail(gr, self.vllm_config, block_size, self.device)
        ):
            self._gr_attention_execution.long_shared_tail_enabled = True
        parent_batches = (
            parent_kv_batch_sizes(gr, self.vllm_config, block_size, self.device)
            if spec.dtype == torch.bfloat16
            else ()
        )
        if parent_batches:
            # Scoring follows the deployment even when a batch uses native Decode.
            self._gr_align_catalog_vocab_window = supports_qwen3_parent_kv(
                gr, self.vllm_config, self.device
            )
        if parent_batches and self._gr_parent_kv_budget_available:
            try:
                self._gr_parent_kv = MLUParentKVPool(
                    layers,
                    parent_batches,
                    width=gr.beam_max_width,
                    max_model_len=self.model_config.max_model_len,
                    group_prompt_attention=True,
                    prefix_caching=self.vllm_config.cache_config.enable_prefix_caching,
                    group_w32_prompt_attention=gr.deployment.mlu_grouped_w32_decode,
                    split_long_prefix=(
                        gr.deployment.mlu_split_long_prefix
                        and gr.beam_max_width not in GROUPED_ONLY_PARENT_KV_WIDTHS
                        and not gr.beam_graph_enabled
                        and not self.vllm_config.cache_config.enable_prefix_caching
                    ),
                )
            except ValueError as error:
                logger.info("MLU parent KV requires compatible native KV pages: %s", error)
            except torch.OutOfMemoryError:
                logger.warning("MLU parent KV workspace unavailable, using native Beam Decode")
        if gr.beam_graph_enabled:
            self._gr_decode_graph = MLUBeamDecodeGraph(self.device, self._decode_hidden)
        if gr.deployment.prefill_graph_enabled:
            self._gr_prefill_graph = MLUBeamPrefillGraph(self.device)
        self._gr_ready = True

    def execute_model(self, scheduler_output, *args, **kwargs):
        retire = _dispatch_retirement_frame(self, scheduler_output)
        if retire is not None:
            return retire
        result = _dispatch_stage_frame(
            self, scheduler_output, MLUModelRunner.execute_model, *args, **kwargs
        )
        if result is not _NOT_A_STAGE_FRAME:
            return result
        return super().execute_model(scheduler_output, *args, **kwargs)

    @torch.inference_mode()
    def execute_gr_stage(self, scheduled, original, *args, **kwargs) -> None:
        owner = self._gr_owner
        if owner is None:
            dispatch = validate_dispatch_session(scheduled)
            (stage,) = validate_dispatch(scheduled, session=dispatch)
            request = stage.session_init
            if request is None:
                raise ValueError("MLU Beam Prefill requires an initialized batch")
            constraint_backend = current_backend(getattr(self, "constraint_backend", None))
            if constraint_backend is None and (
                configured_constraint_mode(self._gr_loaded_config) is not ConstraintMode.NONE
            ):
                raise RuntimeError("MLU Beam requires an initialized constraint table")
            owner = _BeamOwner(
                dispatch,
                stage,
                MLUBeamState(
                    device=self.device,
                    beam_width=stage.beam_params.beam_width,
                    temperature=stage.beam_params.temperature,
                    trie_id=(
                        tuple(item.trie_id for item in request.items)
                        if constraint_backend is not None
                        and constraint_backend.info.table_metadata.trie_count > 1
                        else None
                    ),
                    batch_size=len(request.items),
                    steps=stage.beam_params.max_tokens,
                ),
                self._prompt_block_ids(self._prompt_block_rows(stage)),
                request.protocol_version,
            )
            self._gr_owner = owner
            if isinstance(self._gr_attention_execution, MLUNativeBeamDecode):
                requests = {item.req_id: item for item in scheduled.scheduled_new_reqs}
                prompts = tuple(
                    torch.as_tensor(
                        requests[request_id].prompt_token_ids,
                        dtype=torch.int32,
                        device=self.device,
                    )
                    for request_id in stage.request_ids
                )
                if (
                    tuple(prompt.numel() for prompt in prompts)
                    != stage.num_prompt_tokens_by_request
                ):
                    raise ValueError("MLU Beam native replay requires every complete prompt")
                owner.native_prompts = prompts
            owner.logits = self._prefill_logits(scheduled, original, *args, **kwargs)
            return
        (stage,) = validate_dispatch(scheduled, previous=owner.last_stage, session=owner.dispatch)
        owner.last_stage = stage
        if not owner.terminal:
            owner.logits = self._decode_logits(owner)

    def _prompt_block_rows(self, stage: GRStageMetadata) -> tuple[tuple[int, ...], ...]:
        block_size = self.kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size
        pages = tuple(
            (length + block_size - 1) // block_size for length in stage.num_prompt_tokens_by_request
        )
        if (
            stage.kv_blocks is None
            or len(stage.kv_blocks) != len(pages)
            or any(len(row) < count for row, count in zip(stage.kv_blocks, pages, strict=True))
        ):
            raise ValueError("MLU Beam dispatch does not identify all native prompt KV pages")
        return tuple(row[:count] for row, count in zip(stage.kv_blocks, pages, strict=True))

    def _prompt_block_ids(self, rows: tuple[tuple[int, ...], ...]) -> tuple[torch.Tensor, ...]:
        return tuple(torch.tensor(row, dtype=torch.int32, device=self.device) for row in rows)

    def _prefill_logits(self, scheduled, original, *args, **kwargs) -> torch.Tensor:
        # vLLM 0.33 stages native prefill tokens with a list truth test.
        # The GR dispatcher has already detached these request records.
        for request in scheduled.scheduled_new_reqs:
            if isinstance(request.prefill_token_ids, np.ndarray):
                request.prefill_token_ids = request.prefill_token_ids.tolist()
        pool = self._gr_attention_execution
        if (
            isinstance(pool, MLUNativeBeamDecode)
            and not isinstance(pool, MLUBatchedNativeBeamDecode)
            and len(scheduled.scheduled_new_reqs) == 1
        ):
            cached = scheduled.scheduled_new_reqs[0].num_computed_tokens
        else:
            cached = 0
        graph = self._gr_prefill_graph
        with graph.wrap(self.model) if graph is not None else nullcontext():
            result = original(self, scheduled, *args, **kwargs)
        native = self.execute_model_state
        self.execute_model_state = None
        if result is not None or native is None or native.hidden_states is None:
            raise RuntimeError("MLU native Prefill must return one pending hidden-state batch")
        batch = native.input_batch
        owner = self._gr_owner
        request_ids = owner.last_stage.request_ids
        native_order = tuple(batch.req_ids)
        indices = batch.logits_indices
        if (
            len(native_order) != len(request_ids)
            or set(native_order) != set(request_ids)
            or indices.numel() != len(request_ids)
        ):
            raise ValueError("MLU Beam Prefill must project one final query row per request")
        if native_order != request_ids:
            # Native V2 can reorder cached and cold requests in a mixed batch.
            order = torch.tensor(
                [native_order.index(request_id) for request_id in request_ids],
                device=indices.device,
            )
            indices = indices.index_select(0, order)
        self.postprocess_num_computed_tokens(batch)
        parent_pool = self._gr_parent_kv
        if parent_pool is not None and self._parent_kv_admits(owner):
            width = owner.state.beam_width
            prefix_caching = self.vllm_config.cache_config.enable_prefix_caching
            if (
                width == 128
                or width in GROUPED_ONLY_PARENT_KV_WIDTHS
                or (prefix_caching and parent_pool.uses_grouped_prompt_attention)
                or (
                    not prefix_caching
                    and (
                        width == 4
                        or (
                            width == 32 and self._gr_loaded_config.deployment.mlu_grouped_w32_decode
                        )
                    )
                )
            ):
                # The native runner selects the final query even after a cache hit.
                return self.model.compute_logits(native.hidden_states[indices]).contiguous()
        if isinstance(pool, MLUNativeBeamDecode) and (
            len(request_ids) > 1 or isinstance(pool, MLUBatchedNativeBeamDecode)
        ):
            # Native Prefill can choose a different kernel for ragged
            # batches and cache hits. Calibrate root scores in each prompt's
            # cold geometry after recording the native cache progress.
            return torch.cat(
                [
                    pool.score(self, prompt, prefixes[:1], 1)
                    for prompt, prefixes in zip(
                        owner.native_prompts, owner.state.batch_prefixes, strict=True
                    )
                ]
            )
        if cached and isinstance(pool, MLUNativeBeamDecode):
            if not owner.native_prompts:
                raise RuntimeError("MLU native Beam Prefill requires the admitted prompt")
            return pool.score(self, owner.native_prompts[0], owner.state.active_prefixes, 1)
        return self.model.compute_logits(native.hidden_states[indices]).contiguous()

    def _streaming_projection(self, owner: _BeamOwner) -> MLUConstrainedProjection | None:
        config = getattr(self, "_gr_loaded_config", None)
        stage, state = owner.last_stage, owner.state
        if (
            config is None
            or not config.deployment.mlu_streaming_head
            or state.beam_width not in (32, 128)
            or stage.beam_params.temperature not in (0.0, 1.0)
        ):
            return None
        execution = BeamBatchExecutionView.from_stage_metadata(stage)
        if execution.input_width != state.beam_width:
            return None
        backend = current_backend(getattr(self, "constraint_backend", None))
        if not isinstance(backend, MLUConstraintBackend):
            return None
        weight = eligible_streaming_head(self)
        if weight is None or weight.shape[0] != backend.info.table_metadata.vocab_size:
            return None
        metadata = state.constraint_metadata(execution.input_width, execution.candidate_top_k)
        ids, mask = backend.projection_candidates(metadata)
        return MLUConstrainedProjection(
            weight, ids, mask, width=state.beam_width, top_k=execution.candidate_top_k
        )

    def _decode_logits(self, owner: _BeamOwner) -> torch.Tensor | CompactBeamScores:
        stage, state = owner.last_stage, owner.state
        if stage.kind is not GRStageKind.DECODE or stage.decode_step is None:
            raise RuntimeError("MLU GR Decode requires initialized attention and a Decode frame")
        if self._gr_parent_kv is not None:
            incremental = self._decode_parent_kv(owner, stage.decode_step + 1)
            if incremental is not None:
                return incremental
        pool = self._gr_attention_execution
        scorer = (
            self._streaming_projection(owner)
            if isinstance(pool, (MLUWidePagedBeamDecode, MLUBatchedNativeBeamDecode))
            else None
        )
        if isinstance(pool, MLUBatchedNativeBeamDecode):
            logits = pool.score_batch(
                self,
                owner.native_prompts,
                state.batch_prefixes,
                state.active_mask,
                state.active_counts,
                scorer=scorer,
            )
        elif isinstance(pool, MLUNativeBeamDecode):
            if state.batch_size > 1:
                return pool.score_serial_batch(
                    self, owner.native_prompts, state.batch_prefixes, state.active_counts
                )
            if not owner.native_prompts:
                raise RuntimeError("MLU native Beam Decode requires the admitted prompt")
            prompt = owner.native_prompts[0]
            prefixes = state.active_prefixes
            if not isinstance(pool, MLUWidePagedBeamDecode):
                return pool.score(self, prompt, prefixes, state.beam_width)
            logits = pool.score(self, prompt, prefixes, state.beam_width, scorer=scorer)
        else:
            return self._decode_pooled_logits(owner)
        if scorer is not None:
            self._record_streaming_head(scorer, isinstance(logits, CompactBeamScores))
        return logits

    def _record_streaming_head(self, scorer: MLUConstrainedProjection, used: bool) -> None:
        if used:
            self._gr_streaming_head_stages += 1
            self._gr_streaming_head_projected_rows += scorer.projected_rows
            self._gr_streaming_head_max_tile_columns = max(
                self._gr_streaming_head_max_tile_columns, scorer.max_tile_columns
            )
        else:
            self._gr_streaming_head_fallbacks += 1

    def _parent_kv_admits(self, owner: _BeamOwner) -> bool:
        pool = self._gr_parent_kv
        if pool is None or not pool.supports_batch(owner.state.batch_size):
            return False
        stage, width = owner.last_stage, owner.state.beam_width
        params = stage.beam_params
        fixed_widths = (width,) * CONSTRAINT_TABLE_MAX_DECODE_STEPS
        max_prompt_length = self.model_config.max_model_len - (
            CONSTRAINT_TABLE_MAX_DECODE_STEPS - 1
        )
        return (
            all(0 < length <= max_prompt_length for length in stage.num_prompt_tokens_by_request)
            and params.max_tokens == CONSTRAINT_TABLE_MAX_DECODE_STEPS
            and (
                width in GROUPED_ONLY_PARENT_KV_WIDTHS
                or (
                    params.dynamic_beam_widths in (None, fixed_widths)
                    and params.per_parent_beam_widths in (None, fixed_widths)
                    and params.candidate_width in (None, width)
                )
            )
        )

    def _decode_parent_kv(
        self, owner: _BeamOwner, depth: int
    ) -> torch.Tensor | CompactBeamScores | None:
        stage, state = owner.last_stage, owner.state
        pool = self._gr_parent_kv
        assert pool is not None
        session, owner.parent_kv = owner.parent_kv, None
        cache_enabled = self.vllm_config.cache_config.enable_prefix_caching
        if depth == 1:
            if not self._parent_kv_admits(owner):
                return None
            prompt_blocks = owner.prompt_blocks
            if cache_enabled:
                # Use the pages leased for this Decode dispatch, including
                # any cached pages and the rest of the completed Prefill.
                owner.parent_prompt_pages = self._prompt_block_rows(stage)
                prompt_blocks = self._prompt_block_ids(owner.parent_prompt_pages)
            session = pool.begin(prompt_blocks, stage.num_prompt_tokens_by_request)
        elif depth != CONSTRAINT_TABLE_MAX_DECODE_STEPS - 1 or session is None:
            return None
        elif cache_enabled:
            prompt_pages = self._prompt_block_rows(stage)
            if prompt_pages != owner.parent_prompt_pages:
                assert isinstance(session, MLUGroupedParentKVSession)
                session.bind_prefix_blocks(self._prompt_block_ids(prompt_pages))
                owner.parent_prompt_pages = prompt_pages

        graph = self._gr_decode_graph
        input_ids, active_rows = state.input_ids, state.active_mask
        positions = session.positions(depth)
        compact_width = None
        invariant_down = None
        if (
            depth == 1
            and graph is None
            and not cache_enabled
            and not self._gr_align_catalog_vocab_window
            and isinstance(session, MLUGroupedParentKVSession)
            and session.supports_compact_first_decode()
        ):
            execution = BeamBatchExecutionView.from_stage_metadata(stage)
            if supports_compact_onerec_first_decode(execution):
                input_width = execution.input_width
                batch, width = state.batch_size, state.beam_width
                needs_invariant_down = (batch, width) == (4, 256)
                if needs_invariant_down:
                    model = self.model_config.hf_config
                    invariant_down = CompactFFNDownInvariant.create(
                        batch * input_width, model.intermediate_size, model.hidden_size
                    )
                if not needs_invariant_down or invariant_down is not None:
                    compact_width = input_width
                    input_ids, positions, active_rows = (
                        tensor.view(batch, width)[:, :input_width].reshape(-1)
                        for tensor in (input_ids, positions, active_rows)
                    )
        rows = input_ids.numel()
        with (
            set_forward_context(
                None,
                self.vllm_config,
                num_tokens=rows,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                batch_descriptor=BatchDescriptor(num_tokens=rows, uniform=True),
                slot_mapping={},
            ),
            set_sp_forward_context(None, self.vllm_config, rows, clear_sp_context=True),
        ):
            if compact_width is not None:
                assert isinstance(session, MLUGroupedParentKVSession)
                with (
                    session.decode(1, state.parent_ids, active_rows, input_width=compact_width),
                    preserve_compact_rms_norm(rows, state.input_ids.numel()),
                    invariant_down if invariant_down is not None else nullcontext(),
                ):
                    hidden = self.model(input_ids=input_ids, positions=positions)
                if invariant_down is not None:
                    self._gr_invariant_ffn_down_calls += invariant_down.calls
                    self._gr_invariant_ffn_down_flag_updates += invariant_down.flag_updates
            elif graph is None:
                with session.decode(depth, state.parent_ids, state.active_mask):
                    hidden = self.model(input_ids=state.input_ids, positions=positions)
            else:
                frame = session.decode_context(depth, state.parent_ids, state.active_mask)
                hidden = graph.run_parent_kv(self.model, state.input_ids, positions, frame, depth)
        scorer = self._streaming_projection(owner)
        logits = scorer.score_all(hidden) if scorer is not None else None
        if scorer is not None:
            self._record_streaming_head(scorer, logits is not None)
        if logits is None:
            if depth == 1 and graph is None and self._gr_align_catalog_vocab_window:
                input_width = BeamBatchExecutionView.from_stage_metadata(stage).input_width
                batch, width = state.batch_size, state.beam_width
                if input_width < width:
                    # Project only the rows that Beam selection will consume.
                    hidden = hidden.reshape(batch, width, -1)[:, :input_width]
                    hidden = hidden.reshape(batch * input_width, -1).contiguous()
            logits = self.model.compute_logits(hidden).contiguous()
        self._gr_parent_kv_forwards += 1
        self._gr_parent_kv_rows += rows
        if depth == 1:
            owner.parent_kv = session
        else:
            self._gr_parent_kv_inherited_rows += sum(state.active_counts)
        return logits

    def _decode_pooled_logits(self, owner: _BeamOwner) -> torch.Tensor:
        stage, state = owner.last_stage, owner.state
        pool = self._gr_attention_execution
        assert stage.decode_step is not None
        if stage.decode_step == 0 and isinstance(pool, MLUPagedBeamKVPool):
            # Pack the current owner's prompt before graph capture or replay.
            pool.prepare_prompt(owner.prompt_blocks[0], stage.num_prompt_tokens)
        positions = torch.full(
            (state.beam_width,),
            stage.num_prompt_tokens + stage.decode_step,
            dtype=torch.int32,
            device=self.device,
        )
        forward = (
            self._decode_hidden if self._gr_decode_graph is None else self._gr_decode_graph.run
        )
        hidden = forward(
            state.input_ids,
            positions,
            owner.prompt_blocks[0],
            stage.num_prompt_tokens,
            state.active_mask,
            stage.decode_step + 1,
        )
        return self.model.compute_logits(hidden).contiguous()

    def _decode_hidden(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        prompt_blocks: torch.Tensor,
        prompt_length: int,
        active_rows: torch.Tensor,
        suffix_length: int,
    ) -> torch.Tensor:
        pool = self._gr_attention_execution
        if pool is None or isinstance(pool, MLUNativeBeamDecode):
            raise RuntimeError("MLU GR Decode requires initialized attention")
        width = input_ids.numel()
        with (
            pool.decode(prompt_blocks, prompt_length, active_rows, suffix_length),
            set_forward_context(
                None,
                self.vllm_config,
                num_tokens=width,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                batch_descriptor=BatchDescriptor(num_tokens=width, uniform=True),
                slot_mapping={},
            ),
            set_sp_forward_context(None, self.vllm_config, width, clear_sp_context=True),
        ):
            return self.model(input_ids=input_ids, positions=positions)

    @torch.inference_mode()
    def sample_gr_stage(self, grammar_output=None) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        owner = self._gr_owner
        if owner is None or grammar_output is not None:
            raise RuntimeError("MLU Beam sampling requires a pending stage and no native grammar")
        stage = owner.last_stage
        terminal_result = None
        produced = 0
        if not owner.terminal:
            logits, owner.logits = owner.logits, None
            if logits is None:
                owner.parent_kv = None
                raise RuntimeError("MLU Beam sampling has no pending logits")
            try:
                backend = current_backend(getattr(self, "constraint_backend", None))
                execution = BeamBatchExecutionView.from_stage_metadata(stage)
                if self._gr_align_catalog_vocab_window and isinstance(
                    backend, MLUConstraintBackend
                ):
                    scoring_window = backend.use_catalog_vocab_window()
                else:
                    scoring_window = nullcontext()
                with scoring_window:
                    if stage.is_last_stage:
                        copy_stream = getattr(self, "output_copy_stream", None)
                        if copy_stream is not None and self.device.type == "mlu":
                            payload, limit = owner.state.pack_terminal(
                                logits, backend, stage.output_options, execution=execution
                            )
                            output = _AsyncMLUTerminalOutput(
                                owner.state,
                                stage,
                                owner.protocol_version,
                                payload,
                                limit,
                                copy_stream,
                            )
                            owner.terminal = True
                            owner.parent_kv = None
                            return output
                        result = owner.state.finish(
                            logits, backend, stage.output_options, item_index=0, execution=execution
                        )
                    else:
                        result = owner.state.advance(
                            logits, backend, item_index=0, execution=execution
                        )
            except Exception:
                owner.parent_kv = None
                raise
            failure = result if isinstance(result, BeamBatchFailure) else None
            owner.terminal = failure is not None or stage.is_last_stage
            if owner.terminal:
                owner.parent_kv = None
            if failure is not None:
                terminal_result = BeamBatchResult(
                    owner.protocol_version, stage.session_id, None, failure
                )
            else:
                produced = 1
                if result is not None:
                    terminal_result = _terminal_result(owner.protocol_version, stage, result)
                elif stage.kind is GRStageKind.DECODE:
                    pool = self._gr_attention_execution
                    # Incremental sessions reorder their own pages before the next forward.
                    if (
                        owner.parent_kv is None
                        and pool is not None
                        and not isinstance(pool, MLUNativeBeamDecode)
                    ):
                        pool.reorder(owner.state.parent_ids, owner.state.active_mask)
        return _stage_output(stage, produced, owner.terminal, terminal_result)

    def retire_gr_stage(self, scheduled) -> ModelRunnerOutput:
        retirement = getattr(scheduled, GR_RETIRE_OUTPUT_ATTR)
        owner = self._gr_owner
        if (
            not isinstance(retirement, GRRetireMetadata)
            or scheduled.total_num_scheduled_tokens
            or scheduled.num_scheduled_tokens
            or retirement.session_id not in scheduled.finished_req_ids
            or self._gr_pending_stage_sample is not False
        ):
            raise ValueError("Invalid MLU Beam retirement")
        if owner is None:
            if self._last_gr_retirement != retirement:
                raise ValueError("MLU Beam retirement has no matching owner")
        elif (
            retirement.session_id != owner.last_stage.session_id
            or retirement.owner_generation != owner.last_stage.owner_generation
            or (
                self._last_gr_retirement is not None
                and retirement.retire_id <= self._last_gr_retirement.retire_id
            )
        ):
            raise ValueError("Stale MLU Beam retirement identity")
        else:
            owner.parent_kv = None
            scheduled.finished_req_ids.update(owner.last_stage.request_ids)
            self.finish_requests(scheduled)
            self.free_states(scheduled)
            pool = self._gr_attention_execution
            if pool is not None and not isinstance(pool, MLUNativeBeamDecode):
                pool.reset()
            torch.mlu.current_stream(self.device).synchronize()
            self._gr_owner = None
            self._last_gr_retirement = retirement
        output = ModelRunnerOutput([], {})
        setattr(
            output,
            GR_RETIRE_RESULT_ATTR,
            GRRetireResult(
                retirement.session_id, retirement.owner_generation, retirement.retire_id, True
            ),
        )
        return output

    def gr_graph_status(self) -> dict:
        decode = self._gr_decode_graph
        status = decode.status() if decode is not None else {"captured": {}, "fallback": {}}
        if self._gr_prefill_graph is not None:
            status["prefill"] = self._gr_prefill_graph.status()
        return status

    def gr_streaming_head_status(self) -> dict[str, int]:
        return {
            "stages": self._gr_streaming_head_stages,
            "projected_rows": self._gr_streaming_head_projected_rows,
            "fallbacks": self._gr_streaming_head_fallbacks,
            "tile_budget_elements": VOCAB_TILE_ELEMENTS,
            "max_tile_columns": self._gr_streaming_head_max_tile_columns,
        }

    def gr_parent_kv_status(self) -> dict[str, bool | int]:
        return {
            "enabled": self._gr_parent_kv is not None,
            "decode_forwards": self._gr_parent_kv_forwards,
            "model_rows": self._gr_parent_kv_rows,
            "inherited_parent_rows": self._gr_parent_kv_inherited_rows,
            "invariant_ffn_down_calls": self._gr_invariant_ffn_down_calls,
            "invariant_ffn_down_flag_updates": self._gr_invariant_ffn_down_flag_updates,
        }

    def shutdown(self) -> None:
        self._gr_ready = False
        self._gr_owner = None
        self._gr_parent_kv = None
        prefill, self._gr_prefill_graph = self._gr_prefill_graph, None
        decode, self._gr_decode_graph = self._gr_decode_graph, None
        try:
            if prefill is not None:
                prefill.close()
        finally:
            try:
                if decode is not None:
                    decode.close()
            finally:
                self._gr_attention_execution = None
                try:
                    close_constraint_backend(self)
                finally:
                    super().shutdown()
