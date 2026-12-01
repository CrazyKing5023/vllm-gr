# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host policy for the pinned MLU Beam V1 runtime."""

from typing import Any

from vllm_gr.config import GRConfig
from vllm_gr.platforms.beam_requests import validate_mlu_beam_engine
from vllm_gr.platforms.config import BackendConfigService


class MLUConfigService(BackendConfigService):
    default_worker_decision = True

    def validate_engine(self, config: Any, gr: GRConfig) -> None:
        if gr.beam_max_width is None:
            return
        validate_mlu_beam_engine(config, gr)
        # Cambricon Triton 3.4 does not provide storage on the fake tensors
        # used by vLLM's optional JIT prewarm. Real eager launches compile normally.
        config.kernel_config.enable_jit_warmup = False
