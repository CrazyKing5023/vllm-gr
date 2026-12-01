# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Run real OneRec GR Beam V1 offline and over a loopback OpenAI endpoint."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import yaml

_PROMPT = (
    "Video history: <|sid_begin|><s_a_346><s_b_6566><s_c_5603><|sid_end|>. " * 8
    + "Recommend the next video."
)
_SERVED_NAME = "onerec-mlu-gr-smoke"


def _fixture(
    model: Path, output: Path, width: int
) -> tuple[Any, set[tuple[int, ...]], dict[str, Any]]:
    from transformers import AutoConfig, AutoTokenizer

    from vllm_gr.constraints.artifact import save_constraint_table_artifact
    from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
    from vllm_gr.constraints.json_compiler import compile_relations_json
    from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest

    tokenizer = AutoTokenizer.from_pretrained(model)
    model_config = AutoConfig.from_pretrained(model)
    catalog = [
        (f"<s_a_{a}>", f"<s_b_{b}>", f"<s_c_{a * 4 + b}>")
        for a in range(1, width + 1)
        for b in range(1, 5)
    ]
    legal = {tuple(tokenizer.convert_tokens_to_ids(list(row))) for row in catalog}
    digest = compute_tokenizer_digest(tokenizer)
    table = ConstraintTableArtifactCompiler(
        tokenizer, model_config.vocab_size, tokenizer_digest=digest
    ).compile(compile_relations_json(catalog))
    artifact = output / "synthetic.safetensors"
    artifact_digest = save_constraint_table_artifact(table, artifact)
    gr = {
        "beam_width": None,
        "candidate_width": None,
        "beam_max_width": width,
        "beam_candidate_width": width,
        "max_decode_steps": 3,
        "worker_decision": True,
        "beam_graph_enabled": False,
        "prefill_graph_enabled": False,
        "enable_short_suffix_attention": False,
        "beam_batch_sizes": [1],
        "constraint_mode": "table",
        "constraint_table": {
            "backend": "mlu",
            "max_top_k": width,
            "path": str(artifact),
            "digests": {"artifact": artifact_digest, "tokenizer": digest},
        },
    }
    return tokenizer, legal, gr


def _native_options() -> dict[str, Any]:
    return {
        "enforce_eager": True,
        "enable_prefix_caching": True,
        "enable_chunked_prefill": False,
        "async_scheduling": True,
        "max_model_len": 512,
        "max_num_seqs": 1,
        "max_num_batched_tokens": 512,
        "gpu_memory_utilization": 0.18,
        "distributed_executor_backend": "uni",
    }


def _check(rows: list[tuple[int, ...]], legal: set[tuple[int, ...]], n: int, width: int) -> None:
    if len(rows) != width or any(row not in {tokens[:n] for tokens in legal} for row in rows):
        raise AssertionError(f"Invalid Beam result for width={width}, N={n}: {rows}")


def _offline(
    model: Path,
    legal: set[tuple[int, ...]],
    config: dict[str, Any],
    width: int,
    receipt: dict[str, Any],
) -> None:
    from vllm.sampling_params import BeamSearchParams

    from vllm_gr import GRLLM
    from vllm_gr.entrypoints.beam_search.protocol import OfflineBeamSearchRequest

    prompt = {"prompt": _PROMPT}
    with GRLLM(model=str(model), gr=config, **_native_options()) as engine:

        def params(n: int) -> BeamSearchParams:
            return BeamSearchParams(beam_width=width, max_tokens=n, ignore_eos=True)

        frontend = engine._create_beam_search_client()  # noqa: SLF001
        session = frontend.submit_once(
            frontend.prepare_request(OfflineBeamSearchRequest(prompts=[prompt], params=params(3)))
        )
        frontend.abort(session)
        assert session.closed
        receipt["cancelled_before_wait"] = True
        for n in (1, 2, 3, 3):
            result = engine.beam_search([prompt], params(n), output_mode="compact")[0]
            assert all(sequence.finish_reason == "length" for sequence in result.sequences)
            rows = [tuple(sequence.token_ids) for sequence in result.sequences]
            _check(rows, legal, n, width)
            receipt["cases"].append({"n": n, "tokens": rows})


def _http(
    model: Path,
    output: Path,
    tokenizer: Any,
    legal: set[tuple[int, ...]],
    gr: dict[str, Any],
    width: int,
    receipt: dict[str, Any],
) -> None:
    with socket.socket() as handle:
        handle.bind(("127.0.0.1", 0))
        port = handle.getsockname()[1]
    options = {key.replace("_", "-"): value for key, value in _native_options().items()}
    options["gr"] = gr
    config = output / "serve.yaml"
    config.write_text(yaml.safe_dump(options), encoding="utf-8")
    command = [
        sys.executable,
        "-m",
        "vllm_gr.entrypoints.cli.main",
        "serve",
        str(model),
        "--gr",
        "--config",
        str(config),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        _SERVED_NAME,
    ]
    with (output / "server.log").open("w", encoding="utf-8") as log:
        server = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(
                        f"GR server exited with code {server.returncode}; see {log.name}"
                    )
                try:
                    with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    time.sleep(0.5)
            else:
                raise TimeoutError(f"GR server did not become ready; see {log.name}")
            for n in (1, 2, 3, 3):
                payload = {
                    "model": _SERVED_NAME,
                    "prompt": _PROMPT,
                    "n": width,
                    "max_tokens": n,
                    "ignore_eos": True,
                    "use_beam_search": True,
                    "return_token_ids": True,
                }
                request = Request(
                    f"http://127.0.0.1:{port}/v1/completions",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with urlopen(request, timeout=90) as response:
                        answer = json.load(response)
                except HTTPError as error:
                    raise RuntimeError(f"HTTP {error.code}: {error.read().decode()}") from error
                choices = answer["choices"]
                rows = [
                    tuple(
                        choice.get("token_ids")
                        or tokenizer.encode(choice["text"], add_special_tokens=False)
                    )
                    for choice in choices
                ]
                _check(rows, legal, n, width)
                assert all(choice["finish_reason"] == "length" for choice in choices)
                receipt["cases"].append({"n": n, "tokens": rows, "usage": answer.get("usage")})
            with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
                metrics = response.read().decode().splitlines()
            for name in ("prefix_cache_hits", "prefix_cache_queries"):
                samples = [
                    line.rsplit(maxsplit=1)[1]
                    for line in metrics
                    if line.startswith(f"vllm:{name}_total{{")
                ]
                receipt[name] = sum(float(sample) for sample in samples)
            assert 0 < receipt["prefix_cache_hits"] < receipt["prefix_cache_queries"], receipt
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGTERM)
                try:
                    server.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()
                    raise RuntimeError("GR HTTP server did not shut down gracefully") from None
        if server.returncode not in (0, -signal.SIGTERM):
            raise RuntimeError(f"GR HTTP server exited with code {server.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=4, choices=range(1, 129), metavar="[1-128]")
    parser.add_argument("--mode", choices=("offline", "http", "both"), default="both")
    args = parser.parse_args()
    model, output = args.model.resolve(strict=True), args.output.resolve()
    output.mkdir(parents=True)
    os.environ.update(
        {
            "VLLM_PLUGINS": "mlu,mlu_hijack,vllm_gr",
            "VLLM_USE_V2_MODEL_RUNNER": "0",
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_NO_USAGE_STATS": "1",
        }
    )
    os.environ.setdefault("MLU_VISIBLE_DEVICES", "0")
    receipt: dict[str, Any] = {"status": "FAIL", "model": str(model), "width": args.width}
    try:
        tokenizer, legal, gr = _fixture(model, output, args.width)
        if args.mode in ("offline", "both"):
            receipt["offline"] = {"cases": []}
            _offline(model, legal, gr, args.width, receipt["offline"])
        if args.mode in ("http", "both"):
            receipt["http"] = {"cases": []}
            _http(model, output, tokenizer, legal, gr, args.width, receipt["http"])
        for mode in ("offline", "http"):
            if mode in receipt:
                cases = receipt[mode]["cases"]
                assert cases[-1]["tokens"] == cases[-2]["tokens"]
        if args.mode == "both":
            assert [row["tokens"] for row in receipt["offline"]["cases"]] == [
                row["tokens"] for row in receipt["http"]["cases"]
            ]
        receipt["status"] = "PASS"
    except Exception as error:
        receipt["error"] = str(error)
        raise
    finally:
        (output / "beam-v1.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(receipt["status"], output / "beam-v1.json", flush=True)


if __name__ == "__main__":
    main()
