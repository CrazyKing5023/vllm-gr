# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""MLU Worker integration through the native V2 Runner factory."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm_mlu.v1.worker.gpu_worker import MLUWorker

from vllm_gr.config import GRConfig
from vllm_gr.platforms import get_current_gr_platform, install_gr_platform_on_worker
from vllm_gr.platforms.mlu.platform import requires_native_beam_replay
from vllm_gr.v1.worker.hot_update import reload_trie

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from .model_runner import MLUGRModelRunner


class MLUGRWorker(MLUWorker):
    """Reuse vendor device setup, workspace, model loading and shutdown."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ) -> None:
        from vllm_gr.platforms.mlu.config_patch import apply_mlu_config_patch

        apply_mlu_config_patch()
        get_current_gr_platform().check_and_update_gr_config(vllm_config)
        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )
        install_gr_platform_on_worker(self.vllm_config)

    def _make_model_runner(self) -> MLUGRModelRunner:
        from vllm_mlu._mlu_utils import VLLM_MLU_DP_AR_OVERLAP

        from .model_runner import MLUGRModelRunner

        if self.vllm_config.is_mm_encoder_only or VLLM_MLU_DP_AR_OVERLAP:
            raise ValueError("MLUGRWorker requires the native decoder Runner without DP overlap")
        return MLUGRModelRunner(self.vllm_config, self.device)

    def determine_available_memory(self) -> int:
        available = super().determine_available_memory()
        gr = GRConfig.from_vllm_config(self.vllm_config)
        width = gr.beam_max_width
        if width is None or self.cache_config.kv_cache_memory_bytes:
            return available

        from .native_decode import (
            MLUBatchedNativeBeamDecode,
            MLUNativeBeamDecode,
            MLUWidePagedBeamDecode,
            supports_long_shared_tail,
            uses_native_decode,
        )
        from .parent_kv import (
            ONEREC_GROUPED_PARENT_KV_WIDTHS,
            MLUParentKVPool,
            parent_kv_batch_sizes,
        )

        max_batch = max(gr.deployment.beam_batch_sizes)
        native_replay = requires_native_beam_replay(
            width, max_batch, gr.beam_max_decode_steps, self.model_config.dtype
        )
        if (
            not native_replay
            and max_batch == 1
            and not uses_native_decode(width)
            and not gr.deployment.mlu_paged_decode
        ):
            block_size = getattr(self.cache_config, "block_size", None)
            if block_size is None or not parent_kv_batch_sizes(
                gr, self.vllm_config, block_size, self.device
            ):
                return available
        specs = self.get_kv_cache_spec()
        max_model_len = self.model_config.max_model_len
        if native_replay:
            workspace = MLUNativeBeamDecode.estimate_device_bytes(specs, max_model_len)
        elif max_batch > 1:
            workspace = MLUBatchedNativeBeamDecode.estimate_batched_device_bytes(
                specs,
                width,
                max_batch,
                max_model_len,
                num_attention_heads=self.model_config.get_num_attention_heads(self.parallel_config),
            )
        elif uses_native_decode(width) and gr.deployment.mlu_paged_decode:
            workspace = MLUWidePagedBeamDecode.estimate_wide_device_bytes(
                specs,
                width,
                max_model_len,
                self.model_config.get_num_attention_heads(self.parallel_config),
            )
        elif uses_native_decode(width):
            workspace = MLUNativeBeamDecode.estimate_device_bytes(specs, max_model_len)
        elif gr.deployment.mlu_paged_decode:
            from vllm_gr.v1.attention.backends.beam_attn_mlu import MLUPagedBeamKVPool

            workspace = MLUPagedBeamKVPool.estimate_device_bytes(specs, width, max_model_len)
        else:
            workspace = 0
        if specs and (not native_replay or width in ONEREC_GROUPED_PARENT_KV_WIDTHS):
            spec = next(iter(specs.values()))
            if str(spec.dtype) == "torch.bfloat16":
                if not native_replay and supports_long_shared_tail(
                    gr, self.vllm_config, spec.block_size, self.device
                ):
                    workspace += MLUNativeBeamDecode.estimate_long_tail_device_bytes(specs)
                parent_batches = parent_kv_batch_sizes(
                    gr, self.vllm_config, spec.block_size, self.device
                )
                if parent_batches:
                    parent_bytes = MLUParentKVPool.estimate_device_bytes(
                        specs, parent_batches, width=width, max_model_len=max_model_len
                    )
                    # The scheduler reserves the complete logical generation
                    # extent, one token beyond the kernel's two Decode appends.
                    native_length = max_model_len + 1
                    pages_per_request = (native_length + spec.block_size - 1) // spec.block_size
                    native_pages = max(parent_batches) * pages_per_request + 1
                    native_bytes = native_pages * sum(
                        item.page_size_bytes for item in specs.values()
                    )
                    fits = workspace + parent_bytes + native_bytes <= available
                    self.model_runner._gr_parent_kv_budget_available = fits
                    if fits:
                        workspace += parent_bytes
                    else:
                        logger.info("MLU parent KV disabled by the available workspace budget")
        if workspace == 0:
            return available
        available -= workspace
        if available <= 0:
            raise ValueError(
                f"MLU Beam Decode workspace requires {workspace} bytes within the KV memory budget"
            )
        self.available_kv_cache_memory_bytes -= workspace
        self.block_memory -= workspace
        self.peak_memory += workspace
        # Native vLLM uses this value for its persisted KV startup plan.
        self.peak_activation_memory += workspace
        logger.info("Reserved %d bytes from native KV memory for Beam Decode", workspace)
        return available

    def gr_graph_status(self) -> dict:
        return self.model_runner.gr_graph_status()

    def gr_parent_kv_status(self) -> dict[str, bool | int]:
        return self.model_runner.gr_parent_kv_status()

    def gr_streaming_head_status(self) -> dict[str, int]:
        return self.model_runner.gr_streaming_head_status()

    def reload_trie(self, path: str, version: str) -> dict:
        runner = self.model_runner
        if runner._gr_owner is not None or runner._gr_pending_stage_sample:
            raise ValueError("Drain active MLU Beam work before reloading its Trie")
        return reload_trie(self, path, version)
