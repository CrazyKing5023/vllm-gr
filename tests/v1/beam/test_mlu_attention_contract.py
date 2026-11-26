# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host-only tests for the MLU Attention partition merge contract."""

from __future__ import annotations

from importlib import import_module

import pytest
import torch

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_merge_uses_stable_lse_weights_and_clears_empty_partitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "plugins" / "mlu" / "src"))
    merge = import_module("vllm_gr_mlu.attention").merge_attention
    nan, empty = float("nan"), float("-inf")
    prefix = torch.tensor([[[10.0]], [[nan]], [[nan]], [[8.0]]], dtype=torch.float16)
    suffix = torch.tensor([[[2.0]], [[3.0]], [[nan]], [[nan]]], dtype=torch.float16)
    prefix_lse = torch.tensor([[10000.0], [empty], [empty], [7.0]])
    suffix_lse = torch.tensor([[9999.0], [42.0], [empty], [empty]])
    output = merge(prefix, prefix_lse, suffix, suffix_lse)
    weights = torch.softmax(torch.tensor([1.0, 0.0]), dim=0)
    expected = torch.tensor([float(weights @ torch.tensor([10.0, 2.0])), 3.0, 0.0, 8.0])
    torch.testing.assert_close(output.flatten(), expected.to(torch.float16))
