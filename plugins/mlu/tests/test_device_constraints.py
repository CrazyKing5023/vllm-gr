# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Standalone MLU operator acceptance; does not start a vLLM runtime."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from vllm_gr_mlu.beam import select_beams
from vllm_gr_mlu.kv import reorder_suffix_
from vllm_gr_mlu.provider import MLU_BACKEND

from tests.constraints.test_table import make_table
from vllm_gr.config import ConstraintBackendKind, ConstraintTableSpec
from vllm_gr.constraints.artifact import save_constraint_table_artifact
from vllm_gr.constraints.backend import ConstraintMetadata, ConstraintOutput
from vllm_gr.constraints.cpu_backend import CPUConstraintBackend
from vllm_gr.constraints.loader import load_constraint_backend
from vllm_gr.constraints.table import validate_constraint_table
from vllm_gr.platforms import activate_backend, register_backend
from vllm_gr.platforms.registry import _reset_backend_registry_for_tests


@pytest.fixture  # type: ignore[misc]
def mlu_device():
    mlu = pytest.importorskip("torch_mlu").mlu
    if not mlu.is_available():
        pytest.skip("no MLU device available")
    _reset_backend_registry_for_tests()
    register_backend(MLU_BACKEND)
    activate_backend("mlu")
    try:
        yield torch.device("mlu", mlu.current_device())
    finally:
        _reset_backend_registry_for_tests()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])  # type: ignore[misc]
def test_mlu_constraints_full_vocabulary_parity(
    tmp_path: Path, mlu_device: torch.device, dtype: torch.dtype
) -> None:
    table = make_table()
    path = tmp_path / "table.safetensors"
    digest = save_constraint_table_artifact(table, path)
    spec = ConstraintTableSpec(
        enabled=True,
        backend=ConstraintBackendKind.MLU,
        max_top_k=128,
        path=str(path),
        artifact_digest=digest,
        tokenizer_digest=table.metadata.tokenizer_digest,
    )
    backend = load_constraint_backend(
        spec, device=mlu_device, vocab_size=6, dtype=dtype, max_rows=128
    )
    assert backend is not None
    reference = CPUConstraintBackend(table, backend.info)
    try:
        logits = torch.tensor([0, -1, 1, 2, 3, -2], dtype=dtype).repeat(128, 1)
        temperatures = torch.tensor([0.0, 2.0] * 64, dtype=torch.float32)
        for step in range(3):
            prefixes = torch.tensor([[1, 2, 0], [5, 2, 0]] * 64, dtype=torch.int32)
            result = backend.select(
                logits.to(mlu_device),
                ConstraintMetadata(prefixes.to(mlu_device), temperatures.to(mlu_device), step, 128),
            )
            expected = reference.select(
                logits, ConstraintMetadata(prefixes, temperatures, step, 128)
            )
            assert (
                result.token_ids.device
                == result.logprobs.device
                == result.valid_mask.device
                == mlu_device
            )
            assert torch.equal(result.valid_mask.cpu(), expected.valid_mask)
            mask = expected.valid_mask
            assert torch.equal(result.token_ids.cpu()[mask], expected.token_ids[mask])
            torch.testing.assert_close(
                result.logprobs.cpu(), expected.logprobs, rtol=1e-4, atol=1e-3
            )
    finally:
        backend.close()
        reference.close()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])  # type: ignore[misc]
def test_mlu_constraint_at_onerec_vocabulary_size(
    tmp_path: Path, mlu_device: torch.device, dtype: torch.dtype
) -> None:
    vocab = 176384
    base = make_table()
    offsets = np.full(vocab + 1, 2, dtype=np.int32)
    offsets[:2] = 0
    offsets[-1] = 3
    table = replace(
        base,
        first_token_ids=np.array([1, vocab - 1], dtype=np.int32),
        first_token_offsets=None,
        prefix1_offsets=offsets,
        prefix1_pair_keys=np.array([vocab + 2, vocab + 4, (vocab - 1) * vocab + 5], dtype=np.int64),
        metadata=replace(
            base.metadata,
            vocab_size=vocab,
            total_bytes=base.total_bytes - base.prefix1_offsets.nbytes + offsets.nbytes,
        ),
    )
    validate_constraint_table(table)
    path = tmp_path / "onerec-shape.safetensors"
    artifact_digest = save_constraint_table_artifact(table, path)
    spec = ConstraintTableSpec(
        enabled=True,
        backend=ConstraintBackendKind.MLU,
        max_top_k=128,
        path=str(path),
        artifact_digest=artifact_digest,
        tokenizer_digest=table.metadata.tokenizer_digest,
    )
    rows = 128
    backend = load_constraint_backend(
        spec,
        device=mlu_device,
        vocab_size=vocab,
        dtype=dtype,
        max_rows=rows,
    )
    assert backend is not None
    try:
        logits = torch.full((rows, vocab), -0.5, device=mlu_device, dtype=dtype)
        logits[:, 1] = 2.0
        logits[:, 4] = 0.5
        prefixes = torch.tensor(
            [[1, 2, 0], [vocab - 1, 5, 0]] * 64, device=mlu_device, dtype=torch.int32
        )
        temperature = torch.ones(1, device=mlu_device)
        output = backend.select(logits, ConstraintMetadata(prefixes, temperature, 2, 128))
        assert output.valid_mask.sum(dim=-1).tolist() == [2] * rows
        assert output.token_ids[:, :2].tolist() == [[1, 0], [1, 4]] * 64
        lse = torch.logsumexp(
            torch.tensor([2.0, 0.5, np.log(vocab - 2) - 0.5], dtype=torch.float32), 0
        )
        expected = torch.tensor([[2.0, -0.5], [2.0, 0.5]] * 64) - lse
        torch.testing.assert_close(output.logprobs[:, :2].cpu(), expected, rtol=1e-4, atol=1e-3)
    finally:
        backend.close()


@pytest.mark.parametrize("width", [1, 4, 32, 128])  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])  # type: ignore[misc]
def test_mlu_eager_beam_and_suffix_reorder(
    mlu_device: torch.device, width: int, dtype: torch.dtype
) -> None:
    host = None
    actual = None
    for step in range(3):
        rows = 1 if step == 0 else width
        tokens = torch.arange(rows * width, dtype=torch.int32).reshape(rows, width)
        scores = -torch.arange(width, dtype=torch.float32).expand(rows, -1).contiguous()
        mask = torch.ones_like(tokens, dtype=torch.bool)
        host = select_beams(
            ConstraintOutput(tokens, scores, mask), previous=host, width=width, final=step == 2
        )
        actual = select_beams(
            ConstraintOutput(tokens.to(mlu_device), scores.to(mlu_device), mask.to(mlu_device)),
            previous=actual,
            width=width,
            final=step == 2,
        )
        assert actual.token_ids.device == mlu_device
        assert torch.equal(actual.token_ids.cpu(), host.token_ids)
        assert torch.equal(actual.parent_ids.cpu(), host.parent_ids)
        assert torch.equal(actual.valid_mask.cpu(), host.valid_mask)
        assert torch.equal(actual.scores.cpu(), host.scores)
        assert not actual.device_error.item()
        if step == 1:
            suffix = torch.arange(width * 12, dtype=dtype).reshape(width, 2, 3, 2)
            device_suffix = suffix.to(mlu_device)
            reorder_suffix_(
                device_suffix,
                torch.empty_like(device_suffix),
                actual.parent_ids[:, -1],
                actual.valid_mask,
                length=1,
            )
            suffix[:, :, :1] = suffix[host.parent_ids[:, -1].long(), :, :1]
            torch.testing.assert_close(device_suffix.cpu(), suffix)
