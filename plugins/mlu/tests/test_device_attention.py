# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare the installed-wheel MLU Attention primitives with CPU FP32 GQA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile
from vllm_gr_mlu.attention import decode_attention, prefill_attention
from vllm_gr_mlu.beam import select_beams
from vllm_gr_mlu.constraints.backend import create_constraint_backend
from vllm_gr_mlu.kv import reorder_suffix_

from tests.constraints.test_table import make_table
from vllm_gr.constraints.backend import ConstraintMetadata


@pytest.fixture  # type: ignore[misc]
def mlu() -> Any:
    runtime = pytest.importorskip("torch_mlu").mlu
    if not runtime.is_available():
        pytest.skip("no MLU device available")
    return runtime


def _reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool, scale: float
) -> torch.Tensor:
    repeat = q.shape[-2] // k.shape[-2]
    q = q.float().transpose(1, 2)
    k = k.float().repeat_interleave(repeat, dim=2).transpose(1, 2)
    v = v.float().repeat_interleave(repeat, dim=2).transpose(1, 2)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if causal:
        offset = k.shape[-2] - q.shape[-2]
        allowed = torch.arange(k.shape[-2]) <= (torch.arange(q.shape[-2])[:, None] + offset)
        scores = scores.masked_fill(~allowed, float("-inf"))
    return torch.matmul(scores.softmax(dim=-1), v).transpose(1, 2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])  # type: ignore[misc]
@pytest.mark.parametrize("query_length", [19, 5])  # type: ignore[misc]
def test_paged_prefill_full_or_uncached_tail(
    mlu: Any, dtype: torch.dtype, query_length: int
) -> None:
    pytest.importorskip("flash_attn")
    device = torch.device("mlu", mlu.current_device())
    g = torch.Generator().manual_seed(306)
    key = torch.randn((4, 16, 8, 128), generator=g).to(dtype)
    value = torch.randn((4, 16, 8, 128), generator=g).to(dtype)
    query = torch.randn((query_length, 16, 128), generator=g).to(dtype)
    block_ids = torch.tensor([3, 0, -1], dtype=torch.int32, device=device)
    scale = 0.071
    output = prefill_attention(
        query.to(device),
        key.to(device),
        value.to(device),
        block_ids,
        sequence_length=19,
        scale=scale,
    )
    expected = _reference(
        query[None],
        key[[3, 0]].flatten(0, 1)[None, :19],
        value[[3, 0]].flatten(0, 1)[None, :19],
        causal=True,
        scale=scale,
    )[0]
    assert output.device == device and output.dtype is dtype
    tol = 1e-2 if dtype is torch.bfloat16 else 2e-3
    torch.testing.assert_close(output.cpu().float(), expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])  # type: ignore[misc]
@pytest.mark.parametrize(
    ("width", "prefix", "suffix"), [(1, 0, 0), (4, 19, 0), (4, 0, 2), (32, 19, 1), (128, 19, 2)]
)  # type: ignore[misc]
def test_decode_shared_prefix_private_suffix(
    mlu: Any, dtype: torch.dtype, width: int, prefix: int, suffix: int
) -> None:
    pytest.importorskip("flash_attn")
    device = torch.device("mlu", mlu.current_device())
    g = torch.Generator().manual_seed(603)
    key = torch.randn((4, 16, 8, 128), generator=g).to(dtype)
    value = torch.randn((4, 16, 8, 128), generator=g).to(dtype)
    query = torch.randn((width, 16, 128), generator=g).to(dtype)
    keys = torch.randn((width, 8, 3, 128), generator=g).to(dtype)
    values = torch.randn((width, 8, 3, 128), generator=g).to(dtype)
    mask = torch.arange(width) % 3 != 2
    block_ids = torch.tensor([2, 1, -1], dtype=torch.int32, device=device)
    scale = 0.091
    output = decode_attention(
        query.to(device),
        key.to(device),
        value.to(device),
        block_ids,
        keys.to(device),
        values.to(device),
        mask.to(device),
        prefix_length=prefix,
        suffix_length=suffix,
        scale=scale,
    )
    assert output.device == device and output.dtype is dtype
    if not prefix and not suffix:
        expected = torch.zeros_like(query).float()
    else:
        dense_key = key[[2, 1]].flatten(0, 1)[None, :prefix].expand(width, -1, -1, -1)
        dense_value = value[[2, 1]].flatten(0, 1)[None, :prefix].expand(width, -1, -1, -1)
        full_key = torch.cat((dense_key, keys.transpose(1, 2)[:, :suffix]), dim=1)
        full_value = torch.cat((dense_value, values.transpose(1, 2)[:, :suffix]), dim=1)
        expected = _reference(query[:, None], full_key, full_value, causal=False, scale=scale)[:, 0]
        expected.masked_fill_(~mask[:, None, None], 0)
    tol = 1e-2 if dtype is torch.bfloat16 else 2e-3
    torch.testing.assert_close(output.cpu().float(), expected, atol=tol, rtol=tol)


def test_two_pinned_staging_slots(mlu: Any) -> None:
    device = torch.device("mlu", mlu.current_device())
    producer, consumer = mlu.Stream(), mlu.Stream()
    uploads = [torch.empty(8, pin_memory=True) for _ in range(2)]
    downloads = [torch.empty(8, pin_memory=True) for _ in range(2)]
    written = [mlu.Event(), mlu.Event()]
    copied = [mlu.Event(), mlu.Event()]
    outstanding: list[torch.Tensor | None] = [None, None]
    expected = [0, 0]
    try:
        for step in range(6):
            slot = step % 2
            if outstanding[slot] is not None:
                copied[slot].synchronize()
                assert bool(downloads[slot].eq(expected[slot]).all())
            assert uploads[slot].is_pinned() and downloads[slot].is_pinned()
            uploads[slot].fill_(step)
            with mlu.stream(producer):
                result = uploads[slot].to(device, non_blocking=True) * 2 + 1
                written[slot].record(producer)
            with mlu.stream(consumer):
                consumer.wait_event(written[slot])
                downloads[slot].copy_(result, non_blocking=True)
                copied[slot].record(consumer)
            outstanding[slot] = result  # Retain storage until the consuming copy completes.
            expected[slot] = step * 2 + 1
        for slot, event in enumerate(copied):
            event.synchronize()
            assert bool(downloads[slot].eq(expected[slot]).all())
    finally:
        producer.synchronize()
        consumer.synchronize()


def _mlu_event_names(prof: profile) -> list[str]:
    # torch_mlu may rename the PrivateUse1 enum to MLU when formatting it.
    return [event.name for event in prof.events() if event.device_type == DeviceType.PrivateUse1]


def _copy_directions(names: list[str]) -> set[str]:
    directions = set()
    for name in names:
        normalized = name.lower().replace(" ", "")
        if any(tag in normalized for tag in ("dtoh", "d2h", "devicetohost")):
            directions.add("D2H")
        if any(tag in normalized for tag in ("htod", "h2d", "hosttodevice")):
            directions.add("H2D")
    return directions


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])  # type: ignore[misc]
def test_operator_profile_has_mlu_kernels_without_host_copies(
    mlu: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    pytest.importorskip("flash_attn")
    monkeypatch.chdir(tmp_path)  # The vendor profiler emits raw traces in its cwd.
    device = torch.device("mlu", mlu.current_device())
    activities = [ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]
    host = torch.zeros(8, pin_memory=True)
    target = torch.empty(8, device=device)
    mlu.synchronize()
    with profile(activities=activities) as calibration:
        target.copy_(host, non_blocking=True)
        host.copy_(target, non_blocking=True)
        mlu.synchronize()
    assert _copy_directions(_mlu_event_names(calibration)) == {"H2D", "D2H"}

    query = torch.ones((4, 16, 128), device=device, dtype=dtype)
    pages = torch.ones((3, 16, 8, 128), device=device, dtype=dtype)
    suffix = torch.ones((4, 8, 2, 128), device=device, dtype=dtype)
    scratch = torch.empty_like(suffix)
    blocks = torch.tensor([2, 0], device=device, dtype=torch.int32)
    valid = torch.ones(4, device=device, dtype=torch.bool)
    logits = torch.ones((4, 6), device=device, dtype=dtype)
    backend = create_constraint_backend(
        artifact=make_table(),
        device=device,
        dtype=dtype,
        max_rows=4,
        max_top_k=4,
    )
    temperatures = torch.ones(1, device=device, dtype=torch.float32)
    initial = ConstraintMetadata(
        torch.zeros((1, 3), device=device, dtype=torch.int32), temperatures, 0, 4
    )
    prefill = select_beams(backend.select(logits[:1], initial), previous=None, width=4, final=False)
    # Use an explicit non-empty step-2 prefix so the device lookup exercises searchsorted.
    prefixes = torch.tensor(
        [[1, 2, 0], [3, 5, 0], [1, 4, 0], [2, 0, 0]], device=device, dtype=torch.int32
    )
    decode = ConstraintMetadata(prefixes, temperatures, 2, 4)

    def forward() -> torch.Tensor:
        result = select_beams(
            backend.select(logits, decode), previous=prefill, width=4, final=False
        )
        reorder_suffix_(suffix, scratch, result.parent_ids[:, -1], result.valid_mask, length=1)
        return decode_attention(
            query,
            pages,
            pages,
            blocks,
            suffix,
            suffix,
            valid,
            prefix_length=19,
            suffix_length=2,
        )

    try:
        # Warm the runtime and keep all setup and validation transfers outside the scope.
        forward()
        mlu.synchronize()
        with profile(activities=activities) as prof:
            output = forward()
            mlu.synchronize()
        mlu_names = _mlu_event_names(prof)
        assert "Computation Kernel" in mlu_names
        assert not _copy_directions(mlu_names), mlu_names
        assert output.device == device
    finally:
        backend.close()
