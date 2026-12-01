# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Import-light provider entry point; discovery must not load the vendor stack."""

from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    import torch

    from vllm_gr.constraints.backend import ConstraintBackend
    from vllm_gr.constraints.execution import ConstrainedTopKExecution
    from vllm_gr.constraints.table import ConstraintTable
    from vllm_gr.platforms.identity import PlatformIdentity


class MLUBackendProvider:
    backend_id = "mlu"
    device_type = "mlu"
    api_version = 2
    constraint_backend_api_version = 1
    gr_version_range = None
    vllm_version_range = None
    vendor_version_range = None
    vendor_distribution = "vllm-mlu"
    patch_ids = ("GR-PATCH-023", "GR-PATCH-024")

    def create_config_service(self):
        from .config import MLUConfigService

        return MLUConfigService()

    def matches(self, identity: PlatformIdentity) -> bool:
        return identity.device_type == self.device_type

    def check_environment(self) -> dict[str, str]:
        from importlib.metadata import PackageNotFoundError, version

        from vllm_gr.platforms.errors import UnsupportedBackendError

        required = {"vllm": "0.29.0+mlu0.17.0.pt213", "vllm-mlu": "0.17.0+vllm0.29.0.pt213"}
        try:
            actual = {name: version(name) for name in required}
        except PackageNotFoundError as error:
            raise UnsupportedBackendError(
                "MLU Beam V1 requires the Cambricon vLLM 0.29 PT213 stack"
            ) from error
        if actual != required:
            raise UnsupportedBackendError(
                f"MLU Beam V1 runtime mismatch: expected {required}, found {actual}"
            )
        return actual

    def apply_runtime_patches(self, *, force: bool = False) -> int:
        # The vendor replaces EngineCore and EngineArgs methods at import time.
        import vllm_mlu.mlu_hijack  # noqa: F401
        from vllm_mlu.v1.core.sched.async_scheduler import AsyncScheduler

        from vllm_gr.v1.core.sched.scheduler_patch import apply_scheduler_patch

        from .runtime import install_config_bridge

        apply_scheduler_patch(AsyncScheduler)
        return install_config_bridge()

    def prepare_engine_core(self) -> None:
        self.apply_runtime_patches()

    def get_model_runner_hooks(self):
        from .runtime import RUNNER

        return RUNNER

    def get_attention_execution(self) -> NoReturn:
        from vllm_gr.platforms.errors import UnsupportedBackendError

        raise UnsupportedBackendError("MLU Beam V1 uses native Prefill Attention, not CUSTOM")

    def create_constraint_backend(
        self,
        *,
        artifact: ConstraintTable,
        device: torch.device,
        dtype: torch.dtype,
        max_rows: int,
        max_top_k: int,
    ) -> ConstraintBackend:
        from .constraints.backend import create_constraint_backend

        return create_constraint_backend(
            artifact=artifact, device=device, dtype=dtype, max_rows=max_rows, max_top_k=max_top_k
        )

    def create_constrained_topk_execution(
        self, *, device: str | torch.device | None = None
    ) -> ConstrainedTopKExecution:
        from .constraints.execution import MLUConstrainedTopKExecution

        return MLUConstrainedTopKExecution(device=device)


MLU_BACKEND = MLUBackendProvider()
