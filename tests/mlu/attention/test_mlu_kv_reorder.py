# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check MLU suffix KV bookkeeping with synthetic CPU tensors."""

from __future__ import annotations

import sys
from runpy import run_path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _attention_module(monkeypatch: pytest.MonkeyPatch, **ops: object) -> dict[str, Any]:
    vendor = ModuleType("vllm_mlu")
    setattr(vendor, "_mlu_ops", SimpleNamespace(**ops))
    attention = ModuleType("vllm_mlu.v1.attention.backends.tmo_flash_attn")
    setattr(attention, "TMOFlashAttentionBackend", object)
    setattr(attention, "TMOFlashAttentionImpl", object)
    with monkeypatch.context() as context:
        context.setitem(sys.modules, vendor.__name__, vendor)
        context.setitem(sys.modules, attention.__name__, attention)
        return run_path(str(REPO_ROOT / "vllm_gr/v1/attention/backends/beam_attn_mlu.py"))


def _synthetic_pool(monkeypatch: pytest.MonkeyPatch) -> Any:
    namespace = _attention_module(monkeypatch)
    layers = {}
    for i in range(2):
        impl = namespace["MLUBeamAttentionImpl"]()
        impl.get_beam_prefix_cache = lambda layer: (layer.key, layer.value)
        layers[f"layer-{i}"] = SimpleNamespace(
            impl=impl,
            key=torch.full((3, 1, 4, 2), float(i + 1)),
            value=torch.full((3, 1, 4, 2), float(i + 3)),
        )
    return namespace["MLUBeamKVPool"](layers, width=4)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("parents", "active"),
    [
        ([0, 0, 2, 2], [True, True, True, True]),
        ([3, 1, 0, 2], [True, True, True, True]),
        ([3, 99, 0, -1], [True, False, True, False]),
    ],
    ids=("repeated", "permuted", "inactive"),
)
def test_mlu_reorder_copies_snapshot_and_reset_keeps_paged_prefix(
    monkeypatch: pytest.MonkeyPatch, parents: list[int], active: list[bool]
) -> None:
    pool = _synthetic_pool(monkeypatch)
    snapshots = []
    for i, layer in enumerate(pool._layers.values()):
        suffix = layer.suffix
        values = torch.arange(suffix.numel(), dtype=suffix.dtype).reshape_as(suffix)
        suffix.copy_(values + 100 * i + 1)
        snapshots.append((suffix.clone(), layer.paged_key.clone(), layer.paged_value.clone()))

    pool.reorder(torch.tensor(parents, dtype=torch.int32), torch.tensor(active))

    for layer, (before, _, _) in zip(pool._layers.values(), snapshots, strict=True):
        expected = torch.stack(
            [
                before[:, parent] if valid else torch.zeros_like(before[:, 0])
                for parent, valid in zip(parents, active, strict=True)
            ],
            dim=1,
        )
        torch.testing.assert_close(layer.suffix, expected, rtol=0, atol=0)

    pool.reset()
    for layer, (_, key, value) in zip(pool._layers.values(), snapshots, strict=True):
        assert torch.count_nonzero(layer.suffix).item() == 0
        torch.testing.assert_close(layer.paged_key, key, rtol=0, atol=0)
        torch.testing.assert_close(layer.paged_value, value, rtol=0, atol=0)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("paged", "lse_dtype", "expected_value", "expected_calls"),
    [
        pytest.param(True, None, 1.0, [False], id="paged-output-only"),
        pytest.param(False, torch.float32, 2.0, [True, True], id="split-fp32-lse"),
        pytest.param(False, torch.bfloat16, None, [True], id="split-rejects-bf16-lse"),
    ],
)
def test_decode_requests_lse_only_for_split_attention(
    monkeypatch: pytest.MonkeyPatch,
    paged: bool,
    lse_dtype: torch.dtype | None,
    expected_value: float | None,
    expected_calls: list[bool],
) -> None:
    def fake_flash_attention(
        *,
        q: torch.Tensor,
        out: torch.Tensor,
        block_tables: torch.Tensor | None,
        return_lse: bool,
        **_: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        out.fill_(1.0 if block_tables is not None else 3.0)
        if not return_lse:
            return out
        lse = None if lse_dtype is None else torch.zeros((q.shape[1], q.shape[0]), dtype=lse_dtype)
        return out, lse

    flash_attention = Mock(side_effect=fake_flash_attention)
    namespace = _attention_module(monkeypatch, flash_attention=flash_attention)
    impl = namespace["MLUBeamAttentionImpl"]()
    impl.num_heads = impl.num_kv_heads = 1
    impl.head_size = 2
    impl.scale = 1.0
    cache = torch.zeros((2, 1, 4, 2), dtype=torch.bfloat16)
    impl.get_beam_prefix_cache = lambda layer: (cache, cache)
    layer = SimpleNamespace(layer_name="layer", impl=impl)
    layers = {layer.layer_name: layer}
    block_ids = torch.tensor([0], dtype=torch.int32)
    if paged:
        pool = namespace["MLUPagedBeamKVPool"](layers, width=2, max_prompt_length=4)
        pool.prepare_prompt(block_ids, 4)
    else:
        pool = namespace["MLUBeamKVPool"](layers, width=2)
    inputs = torch.ones((2, 1, 2), dtype=torch.bfloat16)
    output = torch.empty_like(inputs)
    active = torch.tensor([True, False])
    with pool.decode(block_ids, 4, active, 1):
        if expected_value is None:
            with pytest.raises(RuntimeError, match="packed FP32 log-sum-exp"):
                impl.forward(layer, inputs, inputs, inputs, cache, None, output)
        else:
            result = impl.forward(layer, inputs, inputs, inputs, cache, None, output)
            expected = torch.tensor(
                [[[expected_value, expected_value]], [[0, 0]]], dtype=output.dtype
            )
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert [call.kwargs["return_lse"] for call in flash_attention.call_args_list] == expected_calls
