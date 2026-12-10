# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Constraint selection on MLU."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.util import find_spec

import torch

from vllm_gr.config.models import ConstraintBackendKind
from vllm_gr.constraints.backend import (
    ConstraintBackendInfo,
    ConstraintMetadata,
    ConstraintOutput,
    build_constraint_output,
    validate_select_inputs,
)
from vllm_gr.constraints.scoring import (
    INVALID_LOGIT,
    score_selected_tokens,
    score_unscaled_selected_tokens,
)
from vllm_gr.constraints.table import (
    ConstraintTable,
    token_id_window,
    validate_constraint_table,
)


def _has_catalog_scorer(logits: torch.Tensor) -> bool:
    # Keep small windows and the optional Triton dependency on the Torch path.
    return (
        logits.device.type == "mlu" and logits.shape[1] >= 4096 and find_spec("triton") is not None
    )


def _bf16_full_logsumexp(logits: torch.Tensor) -> torch.Tensor:
    # A BF16 max is already an input value. Promote the subtraction and
    # keep the same FP32 exp, sum and log sequence as Torch logsumexp.
    peak = logits.amax(dim=1, keepdim=True).float()
    peak.masked_fill_(peak.abs() == float("inf"), 0.0)
    return (logits - peak).exp_().sum(dim=1, keepdim=True).log_().add_(peak)


class MLUConstraintBackend:
    """Own one canonical table and select candidates on the MLU device."""

    def __init__(
        self,
        table: ConstraintTable,
        *,
        device: torch.device,
        max_rows: int,
        max_top_k: int,
    ) -> None:
        if device.type != "mlu":
            raise ValueError(f"MLU constraint backend requires an MLU device, got {device}")
        if type(max_rows) is not int or max_rows < 1:
            raise ValueError("max_rows must be a positive integer")
        if type(max_top_k) is not int or max_top_k < 1:
            raise ValueError("max_top_k must be a positive integer")
        validate_constraint_table(table)
        self._catalog_vocab_window = token_id_window(
            table.first_token_ids, table.prefix1_values, table.prefix2_values
        )
        self._catalog_vocab_window_enabled = ContextVar("mlu_catalog_vocab_window", default=False)
        root_offsets = table.root_offsets
        self._max_root_degree = int((root_offsets[1:] - root_offsets[:-1]).max())
        tensors = {
            name: torch.from_numpy(getattr(table, name).copy()).to(device)
            for name in table.tensor_names
        }
        self._tensors: dict[str, torch.Tensor] | None = tensors
        self._device = tensors["first_token_ids"].device
        self._info = ConstraintBackendInfo(
            table_metadata=table.metadata,
            backend=ConstraintBackendKind.PLATFORM,
            max_top_k=max_top_k,
            max_rows=max_rows,
            host_memory_bytes=0,
            device_memory_bytes=sum(
                tensor.numel() * tensor.element_size() for tensor in tensors.values()
            ),
        )

    @property
    def info(self) -> ConstraintBackendInfo:
        return self._info

    @property
    def catalog_vocab_window(self) -> tuple[int, int]:
        return self._catalog_vocab_window

    @property
    def active_catalog_vocab_window(self) -> tuple[int, int] | None:
        return self.catalog_vocab_window if self._catalog_vocab_window_enabled.get() else None

    @contextmanager
    def use_catalog_vocab_window(self) -> Iterator[None]:
        """Normalize scoped selections over the CUDA Catalog's logical window."""
        previous = self._catalog_vocab_window_enabled.set(True)
        try:
            yield
        finally:
            self._catalog_vocab_window_enabled.reset(previous)

    def _logical_score_logits(self, logits: torch.Tensor) -> torch.Tensor:
        window = self.active_catalog_vocab_window
        return logits if window is None else logits.narrow(1, *window)

    def _candidates(
        self,
        tensors: dict[str, torch.Tensor],
        metadata: ConstraintMetadata,
        *,
        compact_single_child: bool = False,
        compact_to_degree: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prefixes = metadata.prefix_token_ids
        table = self._info.table_metadata
        trie_ids = metadata.trie_ids if table.trie_count > 1 else None
        if metadata.current_step == 0:
            values = tensors["first_token_ids"]
            max_degree = self._max_root_degree
            if trie_ids is None:
                starts = torch.zeros(prefixes.shape[0], dtype=torch.long, device=self._device)
                counts = torch.full_like(starts, max_degree)
            else:
                offsets = tensors["first_token_offsets"]
                roots = trie_ids.long()
                starts = offsets.index_select(0, roots).long()
                counts = offsets.index_select(0, roots + 1).long() - starts
        else:
            vocab_size = table.vocab_size
            first = prefixes[:, 0].long()
            has_prefix = (first >= 0) & (first < vocab_size)
            prefix_row = first.clamp(0, vocab_size - 1)
            if trie_ids is not None:
                prefix_row = trie_ids.long() * vocab_size + prefix_row
            if metadata.current_step == 1:
                positions = prefix_row
                offsets = tensors["prefix1_offsets"]
                values = tensors["prefix1_values"]
                max_degree = table.max_prefix1_degree
            else:
                second = prefixes[:, 1].long()
                has_prefix = has_prefix & (second >= 0) & (second < vocab_size)
                # Check the components independently to exclude invalid pairs
                # whose encoded key aliases a real prefix.
                keys = prefix_row * vocab_size + second.clamp(0, vocab_size - 1)
                pair_keys = tensors["prefix1_pair_keys"]
                positions = torch.searchsorted(pair_keys, keys).clamp_max(pair_keys.numel() - 1)
                has_prefix = has_prefix & (pair_keys.index_select(0, positions) == keys)
                if compact_single_child:
                    # Each stored pair owns exactly one child in this validated table.
                    children = tensors["prefix2_values"].index_select(0, positions)
                    return children[:, None], has_prefix[:, None]
                offsets = tensors["prefix2_value_offsets"]
                values = tensors["prefix2_values"]
                max_degree = table.max_prefix2_degree

            starts = offsets.index_select(0, positions).long()
            ends = offsets.index_select(0, positions + 1).long()
            counts = (ends - starts).masked_fill(~has_prefix, 0)

        width = max_degree if compact_to_degree else max(metadata.top_k, max_degree)
        slots = torch.arange(width, dtype=torch.long, device=self._device)
        mask = slots < counts[:, None]
        indices = (starts[:, None] + slots).clamp_max(values.numel() - 1)
        return values.index_select(0, indices.flatten()).reshape_as(indices), mask

    def select(self, logits: torch.Tensor, metadata: ConstraintMetadata) -> ConstraintOutput:
        return self._select(logits, metadata, check_trie_id_range=True)[0]

    def projection_candidates(
        self, metadata: ConstraintMetadata
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return legal IDs and validity for an admitted streamed Decode stage."""
        tensors = self._tensors
        if tensors is None:
            raise RuntimeError("MLU constraint backend is closed")
        return self._candidates(tensors, metadata)

    def select_admitted(
        self, logits: torch.Tensor, metadata: ConstraintMetadata
    ) -> ConstraintOutput:
        """Select for a Beam whose Trie selector was checked by EngineCore."""
        return self._select(logits, metadata, check_trie_id_range=False)[0]

    def select_admitted_with_invalid_rows(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, *, unscaled: bool = False
    ) -> tuple[ConstraintOutput, torch.Tensor]:
        """Score admitted candidates and detect NaN/+Inf even in empty buckets."""
        return self._select_admitted_with_invalid_rows(logits, metadata, unscaled=unscaled)

    def select_compact_decode_admitted(
        self,
        logits: torch.Tensor,
        metadata: ConstraintMetadata,
        *,
        min_candidates_per_parent: int,
        unscaled: bool = False,
    ) -> tuple[ConstraintOutput, torch.Tensor]:
        """Return the narrower decode bucket if it can fill the worker's output."""
        return self._select_admitted_with_invalid_rows(
            logits, metadata, unscaled=unscaled, compact_min_width=min_candidates_per_parent
        )

    def _select_admitted_with_invalid_rows(
        self,
        logits: torch.Tensor,
        metadata: ConstraintMetadata,
        *,
        unscaled: bool,
        compact_min_width: int | None = None,
    ) -> tuple[ConstraintOutput, torch.Tensor]:
        candidates, invalid_rows = self._select(
            logits,
            metadata,
            check_trie_id_range=False,
            unscaled=unscaled,
            compact_min_width=compact_min_width,
        )
        if invalid_rows is None:
            scored_logits = self._logical_score_logits(logits)
            # BF16 isposinf can copy the entire logits window to CPU.
            invalid_rows = (scored_logits.isnan() | scored_logits.eq(float("inf"))).any(dim=1)
        return candidates, invalid_rows

    @torch.no_grad()
    def select_single_child_admitted(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, *, unscaled: bool = False
    ) -> tuple[ConstraintOutput, torch.Tensor] | None:
        """Select one terminal child per row when the admitted table permits it.

        The worker may pass `unscaled` when request temperatures are all zero or one.
        The normalizer also identifies poisoned rows in the selected logits window.
        """
        tensors = self._tensors
        if tensors is None:
            raise RuntimeError("MLU constraint backend is closed")
        if metadata.current_step != 2 or self._info.table_metadata.max_prefix2_degree != 1:
            return None
        if logits.device != self._device:
            raise ValueError(f"logits must be on {self._device}, got {logits.device}")
        validate_select_inputs(logits, metadata, self._info, check_trie_id_range=False)

        token_ids, valid_mask = self._candidates(tensors, metadata, compact_single_child=True)
        token_ids = token_ids.masked_fill(~valid_mask, 0)
        scored_logits = self._logical_score_logits(logits)
        window = self.active_catalog_vocab_window
        offset = 0 if window is None else window[0]
        scored = None
        if _has_catalog_scorer(scored_logits):
            from vllm_gr.ops.mlu import beam_catalog_score

            if unscaled:
                scored = beam_catalog_score.score_single_child_mlu(
                    scored_logits, token_ids, valid_mask, vocab_offset=offset
                )
            else:
                scored = beam_catalog_score.score_selected_tokens_mlu(
                    scored_logits, token_ids, valid_mask, metadata.temperatures, vocab_offset=offset
                )
        if scored is not None:
            logprobs, invalid_rows = scored
        elif unscaled:
            logprobs, invalid_rows = score_unscaled_selected_tokens(
                scored_logits, token_ids, valid_mask, vocab_offset=offset
            )
        else:
            logprobs = score_selected_tokens(
                scored_logits, token_ids, valid_mask, metadata.temperatures, vocab_offset=offset
            )
            # BF16 isposinf can copy the entire logits window to CPU.
            invalid_rows = (scored_logits.isnan() | scored_logits.eq(float("inf"))).any(dim=1)
        candidates = build_constraint_output(
            token_ids, logprobs, valid_mask, logits=logits, top_k=1
        )
        return candidates, invalid_rows

    @torch.no_grad()
    def _select(
        self,
        logits: torch.Tensor,
        metadata: ConstraintMetadata,
        *,
        check_trie_id_range: bool,
        unscaled: bool = False,
        compact_min_width: int | None = None,
    ) -> tuple[ConstraintOutput, torch.Tensor | None]:
        tensors = self._tensors
        if tensors is None:
            raise RuntimeError("MLU constraint backend is closed")
        if logits.device != self._device:
            raise ValueError(f"logits must be on {self._device}, got {logits.device}")
        validate_select_inputs(
            logits, metadata, self._info, check_trie_id_range=check_trie_id_range
        )

        window = self.active_catalog_vocab_window
        # K256 uses Torch on this backend. Work on the actual prefix bucket
        # while retaining the same full-vocabulary normalizer.
        compact_bucket = (
            unscaled
            and window is None
            and logits.dtype == torch.bfloat16
            and metadata.current_step == 1
            and metadata.top_k == 256
            and 0 < self._info.table_metadata.max_prefix1_degree < metadata.top_k
        )
        candidate_ids, candidate_mask = self._candidates(
            tensors, metadata, compact_to_degree=compact_bucket
        )
        scores = logits.gather(1, candidate_ids.long()).float()
        scores.masked_fill_(~candidate_mask | scores.isnan(), float("-inf"))
        # Canonical buckets contain ascending legal IDs followed by padding.
        # Stable sorting preserves that order for ties, including valid -inf.
        order = scores.argsort(dim=1, descending=True, stable=True)[:, : metadata.top_k]
        valid_mask = candidate_mask.gather(1, order).contiguous()
        token_ids = candidate_ids.gather(1, order).masked_fill(~valid_mask, 0).contiguous()
        scored_logits = self._logical_score_logits(logits)
        offset = 0 if window is None else window[0]
        scored = None
        if not compact_bucket and metadata.current_step > 0 and _has_catalog_scorer(scored_logits):
            from vllm_gr.ops.mlu import beam_catalog_score

            scored = beam_catalog_score.score_selected_tokens_mlu(
                scored_logits,
                token_ids,
                valid_mask,
                None if unscaled else metadata.temperatures,
                vocab_offset=offset,
            )
        if scored is not None:
            logprobs, invalid_rows = scored
        elif unscaled and (
            window is not None
            or (scored_logits.dtype == torch.bfloat16 and scored_logits.is_contiguous())
        ):
            # Reuse the full FP32 reduction for row validity and skip unit scaling.
            denominators = _bf16_full_logsumexp(scored_logits) if compact_bucket else None
            logprobs, invalid_rows = score_unscaled_selected_tokens(
                scored_logits,
                token_ids,
                valid_mask,
                vocab_offset=offset,
                log_denominators=denominators,
            )
        else:
            logprobs = score_selected_tokens(
                scored_logits, token_ids, valid_mask, metadata.temperatures, vocab_offset=offset
            )
            invalid_rows = None
        output_top_k = metadata.top_k
        if compact_bucket:
            bucket_width = token_ids.shape[1]
            if compact_min_width is not None and bucket_width >= compact_min_width:
                output_top_k = bucket_width
            else:
                padding = (0, output_top_k - bucket_width)
                token_ids = torch.nn.functional.pad(token_ids, padding)
                logprobs = torch.nn.functional.pad(logprobs, padding, value=INVALID_LOGIT)
                valid_mask = torch.nn.functional.pad(valid_mask, padding, value=False)
        return (
            build_constraint_output(
                token_ids, logprobs.contiguous(), valid_mask, logits=logits, top_k=output_top_k
            ),
            invalid_rows,
        )

    def close(self) -> None:
        self._tensors = None
