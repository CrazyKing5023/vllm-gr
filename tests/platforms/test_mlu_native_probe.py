# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host contracts for the MLU native runtime probe, without importing vLLM."""

from __future__ import annotations

from argparse import Namespace
from hashlib import sha256
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace
from typing import Any

import pytest

from plugins.mlu.tools import probe_native

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_probe_records_available_versions_and_source_when_vendor_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "source.tar.gz"
    archive.write_bytes(b"vendored source archive")
    monkeypatch.setattr(
        probe_native.subprocess,
        "run",
        lambda *args, **kwargs: CompletedProcess(args, 0, stdout="MLU device\n", stderr=""),
    )

    def installed(distribution: str) -> str:
        if distribution == "vllm":
            return "0.29.0+mlu0.17.0.pt213"
        raise PackageNotFoundError(distribution)

    monkeypatch.setattr(probe_native, "version", installed)
    args = Namespace(
        output=tmp_path,
        base_vllm_source_archive=archive,
        vllm_version="0.29.0+mlu0.17.0.pt213",
        vendor_distribution="vllm-mlu",
        vendor_version="0.29.0+mlu0.17.0.pt213",
    )
    receipt: dict[str, Any] = {}
    with pytest.raises(RuntimeError, match=r"native runtime version mismatch.*'vllm-mlu': None"):
        probe_native.run(args, receipt)
    assert receipt["base_vllm_source_sha256"] == sha256(archive.read_bytes()).hexdigest()
    assert receipt["versions"] == {"vllm": args.vllm_version, "vllm-mlu": None}
    assert (tmp_path / "cnmon.log").read_text() == "MLU device\n"


def test_probe_inspects_v1_runner_and_rejects_other_placements() -> None:
    runner = SimpleNamespace(
        device=SimpleNamespace(type="mlx"),
        vllm_config=SimpleNamespace(
            use_v2_model_runner=False, scheduler_config=SimpleNamespace(async_scheduling=True)
        ),
        execute_model=lambda scheduler_output, intermediate_tensors=None: None,
        sample_tokens=lambda grammar_output: None,
    )

    worker = SimpleNamespace(model_runner=runner)
    inspect = probe_native.NativeProbeWorkerExtension.gr_mlu_native_probe_inspect
    with pytest.raises(RuntimeError, match="not on MLU"):
        inspect(worker)
    runner.device.type = "mlu"
    observed = inspect(worker)
    assert observed["async_scheduling"] is True
    assert observed["signatures"] == {
        "execute_model": "(scheduler_output, intermediate_tensors=None)",
        "sample_tokens": "(grammar_output)",
    }
    runner.vllm_config.use_v2_model_runner = True
    with pytest.raises(RuntimeError, match="requires ModelRunner V1"):
        probe_native.inspect_worker(worker)
