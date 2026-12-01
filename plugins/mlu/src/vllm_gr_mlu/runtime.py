# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Eager V1 hooks for the supported Cambricon 0.29 runtime."""

from __future__ import annotations

from copy import copy
from functools import wraps
from typing import Any

from vllm_gr.v1.worker.gr_execution import worker_input

from .stage import DECODE_STAGE, MLUStage, retire, shutdown

_IMPLEMENTATION = "mlu-eager-v1"


def install_config_bridge() -> int:
    from vllm_mlu.mlu_config import MluConfig

    from vllm_gr.config.backend_plan import BACKEND_PLAN_KEY
    from vllm_gr.config.parser import GR_CONFIG_KEY
    from vllm_gr.platforms.planning import BACKEND_OPTIONS_KEY

    original = MluConfig.from_vllm_config
    if getattr(original, "_gr_mlu_config_bridge", False):
        return 0
    internal = {GR_CONFIG_KEY, BACKEND_PLAN_KEY, BACKEND_OPTIONS_KEY}

    @wraps(original.__func__)
    def from_vllm_config(cls: type, config: Any) -> Any:
        additional = config.additional_config
        if isinstance(additional, dict) and internal.intersection(additional):
            config = copy(config)
            config.additional_config = {
                key: value for key, value in additional.items() if key not in internal
            }
        return original.__func__(cls, config)

    setattr(from_vllm_config, "_gr_mlu_config_bridge", True)
    MluConfig.from_vllm_config = classmethod(from_vllm_config)
    return 1


def _native_runner() -> Any:
    from vllm_mlu.v1.worker.gpu_model_runner import MLUModelRunner

    return MLUModelRunner


class RunnerInstaller:
    def discover_worker_runners(self) -> tuple[tuple[str, type], ...]:
        return ((_IMPLEMENTATION, _native_runner()),)

    def is_patched(self, runner_class: type) -> bool:
        from vllm_gr.v1.worker.runner_lifecycle import has_runner_lifecycle

        return has_runner_lifecycle(runner_class, _IMPLEMENTATION)

    def install(self) -> None:
        from vllm.model_executor.layers.attention import Attention
        from vllm_mlu.v1.worker.gpu_worker import MLUWorker

        from vllm_gr.v1.beam.dispatch import GR_RETIRE_OUTPUT_ATTR, GR_STAGE_OUTPUT_ATTR
        from vllm_gr.v1.worker.model_runner_patch import (
            close_constraint_backend,
            install_worker_utility_hooks,
            make_load_model_with_constraint_backend,
        )
        from vllm_gr.v1.worker.runner_binding import bind_after_model_load
        from vllm_gr.v1.worker.runner_lifecycle import install_runner_lifecycle

        runner = _native_runner()
        if self.is_patched(runner):
            return
        execute, sample = runner.execute_model, runner.sample_tokens
        native_shutdown = getattr(runner, "shutdown", None)
        attention = Attention.forward

        @wraps(execute)
        def execute_model(self: Any, scheduled: Any, *args: Any, **kwargs: Any) -> Any:
            if getattr(scheduled, GR_RETIRE_OUTPUT_ATTR, None) is not None:
                return retire(self, worker_input(scheduled))
            if getattr(scheduled, GR_STAGE_OUTPUT_ATTR, None):
                owner = getattr(self, "_gr_mlu_owner", None)
                if owner is None:
                    owner = self._gr_mlu_owner = MLUStage(self)
                return owner.execute(worker_input(scheduled), execute, *args, **kwargs)
            return execute(self, scheduled, *args, **kwargs)

        @wraps(sample)
        def sample_tokens(self: Any, grammar_output: Any = None) -> Any:
            owner = getattr(self, "_gr_mlu_owner", None)
            if owner is not None:
                if grammar_output is not None:
                    raise ValueError("MLU Beam V1 does not accept grammar sampling")
                return owner.sample()
            return sample(self, grammar_output)

        def shutdown_runner(self: Any, *args: Any, **kwargs: Any) -> Any:
            shutdown(self)
            close_constraint_backend(self)
            if native_shutdown is not None:
                return native_shutdown(self, *args, **kwargs)
            return None

        @wraps(attention)
        def forward(self: Any, query: Any, key: Any, value: Any, *args: Any, **kwargs: Any) -> Any:
            stage = DECODE_STAGE.get()
            if stage is None:
                return attention(self, query, key, value, *args, **kwargs)
            if args or any(value is not None for value in kwargs.values()):
                raise ValueError(
                    "Explicit Attention output geometry is not supported in Beam Decode"
                )
            return stage.attend(self, query, key, value)

        runner.execute_model = execute_model
        runner.sample_tokens = sample_tokens
        runner.shutdown = shutdown_runner
        runner.load_model = bind_after_model_load(
            make_load_model_with_constraint_backend(runner.load_model, close_runtime=shutdown),
        )
        install_runner_lifecycle(runner, _IMPLEMENTATION, prepare="_prepare_inputs")
        install_worker_utility_hooks(MLUWorker)
        Attention.forward = forward


RUNNER = RunnerInstaller()
