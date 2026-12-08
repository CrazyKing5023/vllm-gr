# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run the Torch-MLU constraint prototype without a vLLM Worker or server."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm_gr.config.models import (
    CONSTRAINT_TABLE_FORMAT,
    ConstraintBackendKind,
    ConstraintTableSpec,
)
from vllm_gr.constraints.artifact import save_constraint_table_artifact
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.backend import INVALID_LOGIT, ConstraintMetadata
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.constraints.loader import load_constraint_backend
from vllm_gr.constraints.mlu_backend import MLUConstraintBackend
from vllm_gr.constraints.table import ConstraintTable, ConstraintTableMetadata

_HIGH_TOKEN = 65_536
_VOCAB_SIZE = 65_540


def _make_table() -> ConstraintTable:
    offsets = np.zeros(_VOCAB_SIZE + 1, dtype=np.int32)
    offsets[[1, 2, _HIGH_TOKEN + 1]] = [2, 1, 1]
    np.cumsum(offsets, out=offsets)
    pair_keys = [2, 4, _VOCAB_SIZE + 3, _HIGH_TOKEN * _VOCAB_SIZE + 2]
    tensors = {
        "first_token_ids": np.asarray([0, 1, _HIGH_TOKEN], dtype=np.int32),
        "prefix1_offsets": offsets,
        "prefix1_values": np.asarray([2, 4, 3, 2], dtype=np.int32),
        "prefix1_pair_keys": np.asarray(pair_keys, dtype=np.int64),
        "prefix2_value_offsets": np.asarray([0, 2, 3, 4, 6], dtype=np.int32),
        "prefix2_values": np.asarray([0, 3, 2, 4, 1, 5], dtype=np.int32),
    }
    return ConstraintTable(
        **tensors,
        metadata=ConstraintTableMetadata(
            format=CONSTRAINT_TABLE_FORMAT,
            artifact_digest=None,
            tokenizer_digest="sha256:" + "0" * 64,
            vocab_size=_VOCAB_SIZE,
            max_prefix1_degree=2,
            max_prefix2_degree=2,
            total_bytes=sum(tensor.nbytes for tensor in tensors.values()),
        ),
    )


@pytest.mark.mlu_test
@pytest.mark.l2
class TestMLUConstraintBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import torch_mlu  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest(f"torch_mlu unavailable: {exc}") from exc
        if not torch.mlu.is_available():
            raise unittest.SkipTest("no MLU device is visible")

    def setUp(self) -> None:
        self.device = torch.device("mlu", torch.mlu.current_device())
        self.table = _make_table()
        self.backend = MLUConstraintBackend(
            self.table, device=self.device, max_rows=16, max_top_k=4
        )
        self.addCleanup(self.backend.close)

    def _metadata(
        self,
        prefixes: list[list[int]],
        temperatures: torch.Tensor,
        step: int,
        top_k: int,
        trie_ids: list[int] | None = None,
    ) -> ConstraintMetadata:
        return ConstraintMetadata(
            torch.tensor(prefixes, device=self.device, dtype=torch.int32),
            temperatures.to(self.device),
            step,
            top_k,
            torch.tensor(trie_ids, device=self.device, dtype=torch.int32)
            if trie_ids is not None
            else None,
        )

    def _check_selection(
        self,
        logits: torch.Tensor,
        prefixes: list[list[int]],
        temperatures: torch.Tensor,
        step: int,
        top_k: int,
        expected: list[list[int]],
        *,
        backend: MLUConstraintBackend | None = None,
        trie_ids: list[int] | None = None,
    ) -> None:
        expected_ids = torch.zeros((len(expected), top_k), dtype=torch.int32)
        expected_mask = torch.zeros_like(expected_ids, dtype=torch.bool)
        for row, tokens in enumerate(expected):
            expected_ids[row, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
            expected_mask[row, : len(tokens)] = True
        divisors = torch.where(temperatures == 0, 1.0, temperatures)
        expected_scores = (logits.float() / divisors[:, None]).log_softmax(dim=1)
        expected_scores = expected_scores.gather(1, expected_ids.long())
        expected_scores.masked_fill_(~expected_mask, INVALID_LOGIT)

        metadata = self._metadata(prefixes, temperatures, step, top_k, trie_ids)
        device_logits = logits.to(self.device)
        backend = self.backend if backend is None else backend
        # The hot path must avoid converting device tensors to host data.
        # When present, selectors have already passed EngineCore admission.
        forbidden = AssertionError("selection synchronized or copied a device tensor to Host")
        select = backend.select if trie_ids is None else backend.select_admitted
        with (
            patch.object(torch.Tensor, "cpu", side_effect=forbidden),
            patch.object(torch.Tensor, "item", side_effect=forbidden),
            patch.object(torch.Tensor, "__bool__", side_effect=forbidden),
        ):
            actual = select(device_logits, metadata)
        torch.testing.assert_close(actual.token_ids.cpu(), expected_ids)
        torch.testing.assert_close(actual.valid_mask.cpu(), expected_mask)
        torch.testing.assert_close(actual.logprobs.cpu(), expected_scores, atol=1e-3, rtol=1e-4)
        self.assertEqual(actual.token_ids.device, self.device)
        self.assertEqual(actual.token_ids.dtype, torch.int32)
        self.assertEqual(actual.logprobs.dtype, torch.float32)
        self.assertEqual(actual.valid_mask.dtype, torch.bool)

    def test_step_zero_stable_cutoff_and_full_vocabulary_scores(self) -> None:
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                logits = torch.full((2, _VOCAB_SIZE), -8.0, dtype=dtype)
                logits[:, [0, 1, _HIGH_TOKEN]] = 2
                logits[:, 7] = 10  # A high-scoring illegal token still enters the denominator.
                self._check_selection(
                    logits,
                    [[-1, -1, -1], [4, 3, 2]],
                    torch.tensor([0.0, 2.0]),
                    0,
                    2,
                    [[0, 1], [0, 1]],
                )

    def test_catalog_vocab_window_is_scoped_and_keeps_global_ids(self) -> None:
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda tokens: list(map(int, tokens)))
        compiler = ConstraintTableArtifactCompiler(
            tokenizer, 8, tokenizer_digest="sha256:" + "0" * 64
        )
        table = compiler.compile(compile_relations_json([["1", "3", "4"], ["2", "3", "5"]]))
        backend = MLUConstraintBackend(table, device=self.device, max_rows=4, max_top_k=3)
        self.addCleanup(backend.close)
        self.assertEqual(backend.catalog_vocab_window, (1, 5))
        self.assertIsNone(backend.active_catalog_vocab_window)

        logits = torch.zeros((3, 8))
        logits[0, 0] = float("nan")
        logits[1, 7] = float("inf")
        logits[2, 3] = float("inf")
        device_logits = logits.to(self.device)
        root_metadata = self._metadata([[-1, -1, -1]] * 3, torch.tensor([2.0]), 0, 3)
        _, full_poison = backend.select_admitted_with_invalid_rows(device_logits, root_metadata)
        self.assertEqual(full_poison.tolist(), [True, True, True])

        with backend.use_catalog_vocab_window():
            root, root_poison = backend.select_admitted_with_invalid_rows(
                device_logits, root_metadata
            )
            self.assertEqual(root_poison.tolist(), [False, False, True])
            unscaled_metadata = self._metadata([[-1, -1, -1]] * 3, torch.ones(1), 0, 3)
            reference, reference_poison = backend.select_admitted_with_invalid_rows(
                device_logits, unscaled_metadata
            )
            unscaled, unscaled_poison = backend.select_admitted_with_invalid_rows(
                device_logits, unscaled_metadata, unscaled=True
            )
            torch.testing.assert_close(unscaled.token_ids, reference.token_ids)
            torch.testing.assert_close(unscaled.valid_mask, reference.valid_mask)
            torch.testing.assert_close(unscaled_poison, reference_poison)
            torch.testing.assert_close(
                unscaled.logprobs, reference.logprobs, rtol=0, atol=0, equal_nan=True
            )
            self.assertEqual(root.token_ids[0].tolist(), [1, 2, 0])
            self.assertEqual(root.valid_mask[0].tolist(), [True, True, False])
            torch.testing.assert_close(
                root.logprobs[0].cpu(), torch.tensor([-np.log(5), -np.log(5), INVALID_LOGIT]),
                rtol=1e-6, atol=1e-6, check_dtype=False,
            )
            with backend.use_catalog_vocab_window():
                terminal_metadata = self._metadata(
                    [[1, 3, -1], [7, 3, -1], [2, 3, -1]], torch.ones(1), 2, 3
                )
                result = backend.select_single_child_admitted(
                    device_logits, terminal_metadata, unscaled=True
                )
                assert result is not None
                terminal, terminal_poison = result
                self.assertEqual(terminal.token_ids.tolist(), [[4], [0], [5]])
                self.assertEqual(terminal.valid_mask.tolist(), [[True], [False], [True]])
                self.assertEqual(terminal_poison.tolist(), [False, False, True])
                self.assertAlmostEqual(terminal.logprobs[0, 0].item(), -np.log(5), places=6)
                self.assertTrue(torch.isnan(terminal.logprobs[2, 0]).item())
            self.assertEqual(backend.active_catalog_vocab_window, (1, 5))

        self.assertIsNone(backend.active_catalog_vocab_window)
        with self.assertRaisesRegex(RuntimeError, "restore scope"):
            with backend.use_catalog_vocab_window():
                raise RuntimeError("restore scope")
        self.assertIsNone(backend.active_catalog_vocab_window)

    def test_multi_trie_keeps_overlapping_prefixes_isolated_at_every_step(self) -> None:
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda tokens: list(map(int, tokens)))
        compiler = ConstraintTableArtifactCompiler(
            tokenizer, 8, tokenizer_digest="sha256:" + "0" * 64
        )
        table = compiler.compile_tries(
            [
                compile_relations_json([["1", "2", "4"], ["1", "3", "7"]]),
                compile_relations_json([["1", "2", "5"], ["1", "6", "0"], ["4", "6", "3"]]),
            ]
        )
        backend = MLUConstraintBackend(table, device=self.device, max_rows=4, max_top_k=3)
        self.addCleanup(backend.close)
        logits = torch.arange(8, dtype=torch.float32).repeat(3, 1)
        temperatures = torch.ones(1)
        for step, prefixes, expected in (
            (0, [[-1, -1, -1]] * 3, [[1], [4, 1], [4, 1]]),
            (1, [[1, -1, -1]] * 3, [[3, 2], [6, 2], [6, 2]]),
            (2, [[1, 2, -1], [1, 2, -1], [1, 3, -1]], [[4], [5], []]),
        ):
            with self.subTest(step=step):
                self._check_selection(
                    logits,
                    prefixes,
                    temperatures,
                    step,
                    3,
                    expected,
                    backend=backend,
                    trie_ids=[0, 1, 1],
                )
        for invalid_ids, message in (
            ([0, -1, 1], "trie_id is outside"),
            ([0, 2, 1], "trie_id is outside"),
            (None, "multi-trie selection requires trie_ids"),
        ):
            with self.subTest(invalid_ids=invalid_ids), self.assertRaisesRegex(ValueError, message):
                backend.select(
                    logits.to(self.device),
                    self._metadata([[-1, -1, -1]] * 3, temperatures, 0, 3, invalid_ids),
                )

    def test_compact_terminal_children_match_wide_scoring(self) -> None:
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda tokens: list(map(int, tokens)))
        compiler = ConstraintTableArtifactCompiler(
            tokenizer, 8, tokenizer_digest="sha256:" + "0" * 64
        )
        table = compiler.compile_tries(
            [
                compile_relations_json([["1", "2", "4"], ["1", "3", "7"]]),
                compile_relations_json([["1", "2", "5"]]),
            ]
        )
        backend = MLUConstraintBackend(table, device=self.device, max_rows=4, max_top_k=3)
        self.addCleanup(backend.close)
        logits = torch.arange(8, dtype=torch.bfloat16).repeat(4, 1)
        logits[0, 7] = 20  # Illegal for this pair, but included in the denominator.
        logits[1, 7] = float("nan")
        logits[2, 0] = float("inf")
        logits[3, :] = float("-inf")
        logits = logits.to(self.device)
        prefixes = [[1, 2, -1], [1, 2, -1], [1, 3, -1], [1, 2, -1]]
        trie_ids = [0, 1, 1, 0]
        forbidden = AssertionError("compact selection synchronized or copied to host")

        for temperatures, unscaled in (([0.0, 1.0, 0.0, 1.0], True), ([0.5, 2.0, 1.0, 0.0], False)):
            with self.subTest(temperatures=temperatures):
                metadata = self._metadata(prefixes, torch.tensor(temperatures), 2, 3, trie_ids)
                wide = backend.select_admitted(logits, metadata)
                with (
                    patch.object(torch.Tensor, "cpu", side_effect=forbidden),
                    patch.object(torch.Tensor, "item", side_effect=forbidden),
                    patch.object(torch.Tensor, "__bool__", side_effect=forbidden),
                ):
                    result = backend.select_single_child_admitted(
                        logits, metadata, unscaled=unscaled
                    )
                assert result is not None
                compact, invalid_rows = result
                torch.testing.assert_close(compact.token_ids, wide.token_ids[:, :1])
                torch.testing.assert_close(compact.valid_mask, wide.valid_mask[:, :1])
                torch.testing.assert_close(
                    compact.logprobs, wide.logprobs[:, :1], rtol=0, atol=0, equal_nan=True
                )
                torch.testing.assert_close(
                    invalid_rows.cpu(), torch.tensor([False, True, True, False])
                )

        metadata = self._metadata(prefixes, torch.ones(1), 1, 3, trie_ids)
        self.assertIsNone(backend.select_single_child_admitted(logits, metadata))
        metadata = self._metadata([[0, 2, -1]], torch.ones(1), 2, 1)
        wide_catalog_logits = torch.zeros((1, _VOCAB_SIZE), device=self.device)
        self.assertIsNone(self.backend.select_single_child_admitted(wide_catalog_logits, metadata))

    def test_compact_fp16_terminal_scores_over_full_vocabulary(self) -> None:
        vocab_size = 8195
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda tokens: list(map(int, tokens)))
        table = ConstraintTableArtifactCompiler(
            tokenizer, vocab_size, tokenizer_digest="sha256:" + "0" * 64
        ).compile_tries([compile_relations_json([["1", "2", "4"]])])
        backend = MLUConstraintBackend(table, device=self.device, max_rows=2, max_top_k=1)
        self.addCleanup(backend.close)
        logits = torch.zeros((2, vocab_size), dtype=torch.float16)
        logits[:, 4] = 2.25
        logits[0, -1] = 9.5  # The illegal high logit affects the full-vocabulary denominator.
        logits[1, -1] = float("inf")
        reference = torch.log_softmax(logits[0].float(), dim=0)[4]
        metadata = self._metadata([[1, 2, -1]] * 2, torch.ones(1), 2, 1)
        result = backend.select_single_child_admitted(
            logits.to(self.device), metadata, unscaled=True
        )
        assert result is not None
        output, invalid_rows = result
        torch.testing.assert_close(
            output.token_ids.cpu().flatten(), torch.tensor([4, 4], dtype=torch.int32)
        )
        torch.testing.assert_close(output.logprobs[0, 0].cpu(), reference, rtol=0, atol=2e-6)
        torch.testing.assert_close(invalid_rows.cpu(), torch.tensor([False, True]))

    def test_step_one_sparse_invalid_and_missing_prefixes(self) -> None:
        prefixes = [[token, -1, -1] for token in (0, 1, _HIGH_TOKEN, 3, -1, _VOCAB_SIZE)]
        logits = torch.zeros(len(prefixes), _VOCAB_SIZE)
        logits[:, 4] = 3
        logits[:, 7] = 10
        self._check_selection(logits, prefixes, torch.ones(1), 1, 4, [[4, 2], [3], [2], [], [], []])

    def test_step_two_int64_keys_and_out_of_range_aliases(self) -> None:
        prefixes = [
            [0, 2, -1],
            [1, 3, -1],
            [_HIGH_TOKEN, 2, -1],
            [0, 3, -1],  # In-range pair missing between two valid keys.
            [_HIGH_TOKEN, 6, -1],  # In-range pair past the final key.
            [-1, _VOCAB_SIZE + 2, -1],  # Aliases (0, 2) without component checks.
            [1, 2 - _VOCAB_SIZE, -1],  # Also aliases (0, 2).
            [0, _VOCAB_SIZE + 3, -1],  # Aliases (1, 3).
            [_VOCAB_SIZE, 2, -1],
            [0, -(2**31), -1],
            [2**31 - 1, 2, -1],
        ]
        logits = torch.zeros(len(prefixes), _VOCAB_SIZE)
        logits[:, 3] = 2
        logits[:, 7] = 10
        self._check_selection(
            logits, prefixes, torch.ones(1), 2, 4, [[3, 0], [4], [1, 5]] + [[]] * 8
        )

    def test_wide_fixed_logit_full_vocabulary_parity(self) -> None:
        for width in (32, 128):
            with self.subTest(width=width):
                second_tokens = list(range(1, width + 1))
                offsets = np.full(_VOCAB_SIZE + 1, width, dtype=np.int32)
                offsets[0] = 0
                tensors = {
                    "first_token_ids": np.asarray([0], dtype=np.int32),
                    "prefix1_offsets": offsets,
                    "prefix1_values": np.asarray(second_tokens, dtype=np.int32),
                    "prefix1_pair_keys": np.asarray(second_tokens, dtype=np.int64),
                    "prefix2_value_offsets": np.arange(width + 1, dtype=np.int32),
                    "prefix2_values": np.full(width, _HIGH_TOKEN, dtype=np.int32),
                }
                table = ConstraintTable(
                    **tensors,
                    metadata=ConstraintTableMetadata(
                        format=CONSTRAINT_TABLE_FORMAT,
                        artifact_digest=None,
                        tokenizer_digest="sha256:" + "0" * 64,
                        vocab_size=_VOCAB_SIZE,
                        max_prefix1_degree=width,
                        max_prefix2_degree=1,
                        total_bytes=sum(tensor.nbytes for tensor in tensors.values()),
                    ),
                )
                backend = MLUConstraintBackend(
                    table, device=self.device, max_rows=width, max_top_k=width
                )
                self.addCleanup(backend.close)
                logits = torch.zeros((width, _VOCAB_SIZE), dtype=torch.bfloat16)
                logits[:, second_tokens] = torch.arange(1, width + 1).to(torch.bfloat16) / 16
                logits[:, -1] = 10
                temperatures = torch.linspace(0.25, 2.0, width)
                self._check_selection(
                    logits[:1], [[-1, -1, -1]], torch.zeros(1), 0, width, [[0]], backend=backend
                )
                self._check_selection(
                    logits,
                    [[0, -1, -1]] * width,
                    temperatures,
                    1,
                    width,
                    [second_tokens[::-1]] * width,
                    backend=backend,
                )
                logits[:, _HIGH_TOKEN] = torch.linspace(-2, 2, width).to(torch.bfloat16)
                self._check_selection(
                    logits,
                    [[0, token, -1] for token in second_tokens],
                    temperatures,
                    2,
                    width,
                    [[_HIGH_TOKEN]] * width,
                    backend=backend,
                )

    def test_nonfinite_logits_preserve_structural_validity(self) -> None:
        logits = torch.full((3, _VOCAB_SIZE), float("-inf"))
        logits[1, 7] = float("nan")
        logits[2, 7] = float("inf")
        metadata = self._metadata([[0, -1, -1]] * 3, torch.ones(1), 1, 4)
        result = self.backend.select(logits.to(self.device), metadata)
        torch.testing.assert_close(
            result.token_ids.cpu(), torch.tensor([[2, 4, 0, 0]] * 3, dtype=torch.int32)
        )
        torch.testing.assert_close(
            result.valid_mask.cpu(), torch.tensor([[True, True, False, False]] * 3)
        )
        scores = result.logprobs.cpu()
        self.assertTrue(torch.isneginf(scores[0, :2]).all())
        self.assertTrue(scores[1:, :2].isnan().all())
        torch.testing.assert_close(scores[:, 2:], torch.full((3, 2), INVALID_LOGIT))

    def test_capacity_and_close(self) -> None:
        self.assertEqual(self.backend.info.backend, ConstraintBackendKind.PLATFORM)
        self.assertEqual(self.backend.info.table_metadata, self.table.metadata)
        self.assertEqual(self.backend.info.host_memory_bytes, 0)
        self.assertEqual(self.backend.info.device_memory_bytes, self.table.total_bytes)
        self.backend.close()
        self.backend.close()
        metadata = self._metadata([[0, 0, 0]], torch.ones(1), 0, 1)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.backend.select(torch.zeros(1, _VOCAB_SIZE, device=self.device), metadata)

    def test_platform_factory_loads_the_canonical_artifact(self) -> None:
        def create_backend(
            table: ConstraintTable,
            *,
            device: torch.device,
            dtype: torch.dtype,
            max_rows: int,
            max_top_k: int,
        ) -> MLUConstraintBackend:
            self.assertEqual(dtype, torch.bfloat16)
            return MLUConstraintBackend(
                table, device=device, max_rows=max_rows, max_top_k=max_top_k
            )

        platform = SimpleNamespace(
            backend_id="mlu",
            canonical_constraint_backend="platform",
            create_constraint_backend=create_backend,
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "catalog.safetensors"
            digest = save_constraint_table_artifact(self.table, path)
            spec = ConstraintTableSpec(
                path=str(path),
                backend=ConstraintBackendKind.AUTO,
                max_top_k=2,
                artifact_digest=digest,
                tokenizer_digest=self.table.metadata.tokenizer_digest,
                enabled=True,
            )
            with patch("vllm_gr.platforms.get_current_gr_platform", return_value=platform):
                backend = load_constraint_backend(
                    spec,
                    device=self.device,
                    vocab_size=_VOCAB_SIZE,
                    dtype=torch.bfloat16,
                    max_rows=1,
                )

        assert backend is not None
        self.addCleanup(backend.close)
        self.assertEqual(backend.info.table_metadata.artifact_digest, digest)
        logits = torch.zeros((1, _VOCAB_SIZE), dtype=torch.bfloat16, device=self.device)
        logits[0, _HIGH_TOKEN] = 7
        logits[0, 1] = 3
        result = backend.select(logits, self._metadata([[-1, -1, -1]], torch.ones(1), 0, 2))
        torch.testing.assert_close(
            result.token_ids.cpu(), torch.tensor([[_HIGH_TOKEN, 1]], dtype=torch.int32)
        )


@pytest.mark.cpu_test
@pytest.mark.l1
class TestPlacement(unittest.TestCase):
    def test_rejects_cpu(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires an MLU device"):
            MLUConstraintBackend(_make_table(), device=torch.device("cpu"), max_rows=1, max_top_k=1)


if __name__ == "__main__":
    unittest.main()
