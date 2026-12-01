# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-owner MLU Beam V1 stages with native Prefill and private suffix KV."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

import torch

from vllm_gr.config import GRConfig, resolve_candidate_width
from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.v1.beam.batch_contracts import (
    BEAM_BATCH_PROTOCOL_VERSION,
    BeamBatchFailure,
    BeamBatchOutput,
    BeamBatchRequest,
    BeamBatchResult,
    BeamOutputSequence,
    BeamRequestOutput,
)
from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_OUTPUT_ATTR,
    GR_RETIRE_RESULT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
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

from .attention import decode_attention
from .beam import EagerBeamSelection, select_beams
from .kv import reorder_suffix_

DECODE_STAGE: ContextVar[MLUStage | None] = ContextVar("gr_mlu_decode_stage", default=None)


def _output(request_ids: tuple[str, ...] = ()) -> Any:
    from vllm.v1.outputs import ModelRunnerOutput

    return ModelRunnerOutput(
        req_ids=list(request_ids),
        req_id_to_index={request_id: index for index, request_id in enumerate(request_ids)},
        sampled_token_ids=[[0] for _ in request_ids],
    )


class MLUStage:
    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.pending: GRStageMetadata | None = None
        self.previous: GRStageMetadata | None = None
        self.session: GRDispatchSession | None = None
        self.request: BeamBatchRequest | None = None
        self.logits: torch.Tensor | None = None
        self.beams: EagerBeamSelection | None = None
        self.blocks: torch.Tensor | None = None
        self.suffix: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.error: Exception | None = None

    @torch.inference_mode()
    def execute(self, scheduled: Any, native: Any, *args: Any, **kwargs: Any) -> None:
        if self.pending is not None or self.error is not None:
            raise RuntimeError("MLU Beam must sample or retire the previous stage first")
        try:
            if self.session is None:
                self.session = validate_dispatch_session(scheduled)
            (stage,) = validate_dispatch(scheduled, session=self.session, previous=self.previous)
            if len(stage.request_ids) != 1:
                raise ValueError("MLU Beam V1 admits only one logical request")
            self.pending = stage
            if stage.kind is GRStageKind.PREFILL:
                self.request = stage.session_init
                if self.request is None:
                    raise RuntimeError("MLU Beam Prefill did not carry a session request")
                out = native(self.runner, scheduled, *args, **kwargs)
                state = self.runner.execute_model_state
                if out is not None or state is None:
                    raise RuntimeError("Native MLU Prefill did not publish logits")
                self.logits = state.logits
                self.runner.execute_model_state = None
                self.runner.kv_connector_output = None
            else:
                self.logits = self._decode(scheduled, stage)
        except Exception as exc:
            self.error = exc
            self.logits = None
            self.pending = None
            raise

    def _decode(self, scheduled: Any, stage: GRStageMetadata) -> torch.Tensor:
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import set_forward_context

        if self.beams is None or stage.decode_step is None:
            raise RuntimeError("MLU Decode has no previous Beam state")
        runner = self.runner
        event = getattr(runner, "prepare_inputs_event", None)
        if event is not None:
            event.synchronize()
        runner._update_states(scheduled)
        if stage.kv_blocks is None or len(stage.kv_blocks) != 1:
            raise RuntimeError("MLU Decode requires one native KV group")
        # Only the shared prompt pages are read by Attention.
        self.blocks = torch.tensor(stage.kv_blocks[0], device=runner.device, dtype=torch.long)
        inputs = self.beams.token_ids[:, -1].contiguous()
        positions = torch.full_like(
            inputs, stage.num_prompt_tokens + stage.decode_step, dtype=torch.int32
        )
        token = DECODE_STAGE.set(self)
        try:
            with set_forward_context(
                None,
                runner.vllm_config,
                num_tokens=inputs.numel(),
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
            ):
                hidden = runner._model_forward(
                    input_ids=inputs,
                    positions=positions,
                    intermediate_tensors=None,
                    inputs_embeds=None,
                )
                logits = runner.model.compute_logits(hidden)
        finally:
            DECODE_STAGE.reset(token)
        if not isinstance(logits, torch.Tensor):
            raise RuntimeError("MLU Decode did not publish logits")
        return logits

    def attend(
        self, layer: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        stage, beams = self.pending, self.beams
        assert (
            stage is not None
            and stage.decode_step is not None
            and beams is not None
            and self.blocks is not None
        )
        width, heads, dim = stage.beam_params.beam_width, layer.num_kv_heads, layer.head_size
        name = layer.layer_name
        if name not in self.suffix:
            shape = (width, heads, max(1, stage.beam_params.max_tokens - 1), dim)
            k = torch.zeros(shape, dtype=key.dtype, device=key.device)
            self.suffix[name] = (k, torch.zeros_like(k), torch.empty_like(k))
        k, v, _ = self.suffix[name]
        step = stage.decode_step
        valid = beams.valid_mask[:, None, None]
        k[:, :, step].copy_(key.reshape(width, heads, dim).masked_fill(~valid, 0))
        v[:, :, step].copy_(value.reshape(width, heads, dim).masked_fill(~valid, 0))
        # Vendor 0.29 uses K/V interleaved by head inside the native page.
        key_pages, value_pages, _, _ = layer.impl._get_kv_cache(layer.kv_cache, layer, False)
        out = decode_attention(
            query.reshape(width, layer.num_heads, dim),
            key_pages.transpose(1, 2),
            value_pages.transpose(1, 2),
            self.blocks,
            k,
            v,
            beams.valid_mask,
            prefix_length=stage.num_prompt_tokens,
            suffix_length=step + 1,
            scale=layer.impl.scale,
        )
        return out.reshape(width, -1)

    @torch.inference_mode()
    def sample(self) -> Any:
        if self.error is not None:
            raise RuntimeError("MLU Beam execute failed") from self.error
        stage, logits = self.pending, self.logits
        if stage is None or logits is None or self.request is None:
            raise RuntimeError("MLU Beam sample requires a pending execute")
        try:
            cfg = GRConfig.from_vllm_config(self.runner.vllm_config)
            rows = 1 if self.beams is None else stage.beam_params.beam_width
            tokens = torch.zeros((rows, 3), dtype=torch.int32, device=logits.device)
            if self.beams is not None:
                tokens[:, : stage.stage_index].copy_(self.beams.token_ids)
            candidates = self.runner.constraint_backend.select(
                logits.contiguous(),
                ConstraintMetadata(
                    tokens,
                    torch.full(
                        (1,),
                        stage.beam_params.temperature,
                        dtype=torch.float32,
                        device=logits.device,
                    ),
                    stage.stage_index,
                    resolve_candidate_width(cfg),
                ),
            )
            self.beams = select_beams(
                candidates,
                previous=self.beams,
                width=stage.beam_params.beam_width,
                final=stage.is_last_stage,
            )
            terminal = None
            if stage.is_last_stage:
                terminal = self._result(stage)
                self.close()
            elif stage.decode_step is not None:
                parent = self.beams.parent_ids[:, -1]
                for key, value, scratch in self.suffix.values():
                    reorder_suffix_(
                        key, scratch, parent, self.beams.valid_mask, length=stage.decode_step + 1
                    )
                    reorder_suffix_(
                        value, scratch, parent, self.beams.valid_mask, length=stage.decode_step + 1
                    )
            result = _output(stage.request_ids)
            setattr(
                result,
                GR_WORKER_RESULT_ATTR,
                {
                    stage.session_id: GRWorkerResult(
                        stage.session_id,
                        stage.dispatch_id,
                        stage.stage_index,
                        1,
                        stage.output_device_state,
                        stage.is_last_stage,
                        terminal,
                        stage.is_last_stage,
                        stage.owner_generation,
                    )
                },
            )
            self.previous, self.pending, self.logits = stage, None, None
            return result
        except Exception as exc:
            self.error = exc
            self.logits = None
            self.pending = None
            raise

    def _result(self, stage: GRStageMetadata) -> BeamBatchResult:
        assert self.beams is not None and self.request is not None
        batch_id = self.request.batch_id
        options = stage.output_options
        if bool(self.beams.device_error.item()):
            return BeamBatchResult(
                BEAM_BATCH_PROTOCOL_VERSION,
                batch_id,
                None,
                BeamBatchFailure("beam_device_error", "Non-finite MLU Beam score", 0),
            )
        limit = options.num_return_sequences
        valid = self.beams.valid_mask[:limit].tolist()
        ids = self.beams.token_ids[:limit].tolist()
        scores = (
            self.beams.scores[:limit].tolist()
            if options.include_cumulative_logprob
            else [None] * len(valid)
        )
        parents = (
            self.beams.parent_ids[:limit].tolist()
            if options.include_parent_beam_indices
            else [()] * len(valid)
        )
        output = tuple(
            BeamOutputSequence(tuple(token_ids), score, tuple(history), "length", None)
            for token_ids, score, history, is_valid in zip(ids, scores, parents, valid)
            if is_valid
        )
        if not output:
            return BeamBatchResult(
                BEAM_BATCH_PROTOCOL_VERSION,
                batch_id,
                None,
                BeamBatchFailure("no_valid_beams", "No valid final Beam candidates", 0),
            )
        item = self.request.items[0]
        return BeamBatchResult(
            BEAM_BATCH_PROTOCOL_VERSION,
            batch_id,
            BeamBatchOutput((BeamRequestOutput(item.item_index, item.request.request_id, output),)),
            None,
        )

    def close(self) -> None:
        # No queued suffix work may outlive its owner or release receipt.
        from torch_mlu import mlu

        mlu.current_stream(self.runner.device).synchronize()
        self.suffix.clear()
        self.blocks = self.beams = self.logits = None
        self.runner._gr_mlu_owner = None


def retire(runner: Any, scheduled: Any) -> Any:
    metadata = getattr(scheduled, GR_RETIRE_OUTPUT_ATTR)
    if (
        not isinstance(metadata, GRRetireMetadata)
        or scheduled.total_num_scheduled_tokens
        or scheduled.num_scheduled_tokens
        or getattr(scheduled, GR_STAGE_OUTPUT_ATTR, None)
        or metadata.session_id not in scheduled.finished_req_ids
    ):
        raise ValueError("Invalid MLU Beam retirement frame")
    replay = getattr(runner, "_gr_mlu_retirement", None)
    if replay is not None and replay[0] == metadata:
        return replay[1]
    owner = getattr(runner, "_gr_mlu_owner", None)
    if (
        owner is None
        or owner.pending is not None
        or owner.previous is None
        or (owner.previous.session_id, owner.previous.owner_generation)
        != (metadata.session_id, metadata.owner_generation)
    ):
        raise RuntimeError("MLU Beam retirement has no matching live owner")
    owner.close()
    runner._update_states(scheduled)
    result = _output()
    setattr(
        result,
        GR_RETIRE_RESULT_ATTR,
        GRRetireResult(metadata.session_id, metadata.owner_generation, metadata.retire_id, True),
    )
    runner._gr_mlu_retirement = metadata, result
    return result


def shutdown(runner: Any) -> None:
    owner = getattr(runner, "_gr_mlu_owner", None)
    if owner is not None:
        owner.close()
