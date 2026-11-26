# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Probe a pinned native MLU vLLM image without enabling the GR general plugin."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import subprocess
import traceback
from importlib.metadata import version
from pathlib import Path
from typing import Any


def inspect_worker(worker: Any) -> dict[str, Any]:
    runner = worker.model_runner
    device = runner.device
    if device.type != "mlu":
        raise RuntimeError(f"native Worker Runner is not on MLU: {device!s}")
    signatures = {
        name: str(inspect.signature(getattr(runner, name)))
        for name in ("execute_model", "sample_tokens")
    }
    return {
        "worker": f"{type(worker).__module__}.{type(worker).__qualname__}",
        "runner": f"{type(runner).__module__}.{type(runner).__qualname__}",
        "device": str(device),
        "signatures": signatures,
    }


def run(args: argparse.Namespace, receipt: dict[str, Any]) -> None:
    result = subprocess.run(["cnmon", "info"], capture_output=True, text=True, check=False)
    (args.output / "cnmon.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    result.check_returncode()
    observed = {
        "vllm": version("vllm"),
        args.vendor_distribution: version(args.vendor_distribution),
    }
    receipt["versions"] = observed
    if observed != {"vllm": args.vllm_version, args.vendor_distribution: args.vendor_version}:
        raise RuntimeError(
            f"installed native runtime versions differ from the requested pins: {observed}"
        )

    plugins = tuple(item.strip() for item in args.plugins.split(",") if item.strip())
    if not plugins or "vllm_gr" in plugins:
        raise ValueError("select only the required vendor plugins, not vllm_gr")
    os.environ.update(
        {
            "VLLM_PLUGINS": ",".join(plugins),
            "VLLM_USE_V2_MODEL_RUNNER": "0",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )
    import torch
    import torch_mlu
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform

    if current_platform.device_type != "mlu" or not torch_mlu.mlu.is_available():
        raise RuntimeError("vendor vLLM did not select an available MLU platform")
    receipt["torch"] = str(torch.__version__)
    receipt["torch_mlu"] = str(torch_mlu.__version__)
    native_device = torch_mlu.mlu.current_device()
    props = torch_mlu.mlu.get_device_properties(native_device)
    receipt["device"] = {
        "index": native_device,
        "name": str(props.name),
        "bytes": props.total_memory,
    }

    prompt = args.prompt_file.read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError("prompt file must contain a non-empty prompt")
    receipt["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
    model = args.model.resolve(strict=True)
    if not model.is_dir():
        raise ValueError("model must be a local model snapshot directory")
    llm = LLM(
        model=str(model),
        tokenizer=str(model),
        trust_remote_code=args.trust_remote_code,
        dtype=args.dtype,
        enforce_eager=True,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        distributed_executor_backend="uni",
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        max_model_len=args.max_model_len,
        max_num_seqs=1,
    )
    workers = llm.collective_rpc(inspect_worker)
    receipt["workers"] = workers
    if len(workers) != 1:
        raise RuntimeError(f"expected one native execution worker, found {len(workers)}")
    outputs = llm.generate(
        [prompt],
        SamplingParams(temperature=0, min_tokens=3, max_tokens=3, ignore_eos=True),
        use_tqdm=False,
    )
    if len(outputs) != 1 or len(outputs[0].outputs) != 1:
        raise RuntimeError("native generation did not return one request result")
    output = outputs[0].outputs[0]
    if len(output.token_ids) != 3 or output.finish_reason != "length":
        raise RuntimeError(
            "native generation must complete three tokens, including two Decode steps"
        )
    receipt["returned_token_count"] = len(output.token_ids)
    receipt["finish_reason"] = output.finish_reason


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, required=True, help="Local OneRec model/tokenizer snapshot"
    )
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--tokenizer-revision", required=True)
    parser.add_argument(
        "--runtime-revision", required=True, help="Pinned image digest or environment ID"
    )
    parser.add_argument(
        "--base-vllm-commit", required=True, help="Base commit supplied by the image owner"
    )
    parser.add_argument("--vllm-version", required=True)
    parser.add_argument("--vendor-distribution", default="vllm-mlu")
    parser.add_argument("--vendor-version", required=True)
    parser.add_argument("--plugins", default="mlu", help="Comma-delimited vendor vLLM plugin names")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument(
        "--trust-remote-code", action="store_true", help="Trust local snapshot code"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.vendor_distribution.lower().replace("_", "-") == "vllm":
        parser.error("vendor distribution must not replace the base vLLM version check")
    args.output.mkdir(parents=True)
    receipt: dict[str, Any] = {
        "status": "FAIL",
        "scope": "native eager smoke only",
        **{
            name: getattr(args, name)
            for name in (
                "model_revision",
                "tokenizer_revision",
                "runtime_revision",
                "base_vllm_commit",
                "dtype",
                "vllm_version",
                "vendor_distribution",
                "vendor_version",
                "max_model_len",
                "plugins",
            )
        },
    }
    try:
        run(args, receipt)
    except Exception as error:
        receipt["error"] = str(error)
        traceback.print_exc()
    else:
        receipt["status"] = "PASS"
    finally:
        path = args.output / "native.json"
        path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"{receipt['status']}: {path}")
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
