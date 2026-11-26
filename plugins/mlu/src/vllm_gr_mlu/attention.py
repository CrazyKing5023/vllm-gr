# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Standalone eager MLU Attention over paged prefix and private suffix KV."""

from __future__ import annotations

import math

import torch

from .constraints.selection import LOGIT_DTYPES, require_mlu_device


def _validate_query(query: torch.Tensor, scale: float | None) -> None:
    require_mlu_device(query.device)
    if query.ndim != 3 or not all(query.shape) or query.dtype not in LOGIT_DTYPES:
        raise ValueError("MLU Attention query must be nonempty fp16/bf16 [rows, heads, dim]")
    if scale is not None and (not math.isfinite(scale) or scale <= 0):
        raise ValueError("MLU Attention softmax scale must be finite and positive")


def _validate_kv(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> None:
    if (
        key.ndim != 4
        or key.shape != value.shape
        or key.shape[-1] != query.shape[-1]
        or not key.shape[-2]
        or query.shape[-2] % key.shape[-2]
        or not (query.device == key.device == value.device)
        or not (query.dtype == key.dtype == value.dtype)
    ):
        raise ValueError("MLU Attention KV has incompatible shape, GQA ratio, dtype or device")


def _prefix_kv(
    query: torch.Tensor,
    key_pages: torch.Tensor,
    value_pages: torch.Tensor,
    block_ids: torch.Tensor,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_kv(query, key_pages, value_pages)
    if not key_pages.is_contiguous() or not value_pages.is_contiguous():
        raise ValueError("MLU prefix KV must be contiguous [blocks, block size, KV heads, dim]")
    page_size = key_pages.shape[1]
    if type(length) is not int or length < 0 or page_size < 1:
        raise ValueError("MLU Attention prefix length or block size is invalid")
    block_count = (length + page_size - 1) // page_size
    if (
        block_ids.ndim != 1
        or block_ids.numel() < block_count
        or block_ids.dtype not in (torch.int32, torch.int64)
        or block_ids.device != query.device
    ):
        raise ValueError("MLU Attention requires enough on-device prefix block IDs")
    # Only the live slice is used: unused entries may contain sentinel IDs.
    # The Runner must ensure allocated block IDs are in bounds.
    blocks = block_ids[:block_count].to(torch.long)

    def gather(pages: torch.Tensor) -> torch.Tensor:
        dense = pages.index_select(0, blocks).flatten(0, 1)
        return dense[:length].unsqueeze(0)

    return gather(key_pages), gather(value_pages)


def _flash(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    causal: bool,
    scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from flash_attn import flash_attn_func

    output, lse, _ = flash_attn_func(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        dropout_p=0.0,
        softmax_scale=scale,
        causal=causal,
        return_attn_probs=True,
    )
    batch, rows, heads, _ = query.shape
    # Cambricon's wheel returns [heads, batch * rows], not the CUDA layout.
    if (
        not isinstance(output, torch.Tensor)
        or not isinstance(lse, torch.Tensor)
        or output.shape != query.shape
        or lse.shape != (heads, batch * rows)
        or not (output.device == lse.device == query.device)
        or output.dtype != query.dtype
        or lse.dtype != torch.float32
    ):
        raise RuntimeError("Unexpected MLU FlashAttention output or LSE ABI")
    return output, lse.transpose(0, 1).reshape(batch, rows, heads)


def merge_attention(
    prefix: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix: torch.Tensor,
    suffix_lse: torch.Tensor,
) -> torch.Tensor:
    """Combine partition outputs via FP32 LSE; -inf marks an empty partition."""
    if (
        prefix.ndim != 3
        or prefix.shape != suffix.shape
        or prefix_lse.shape != prefix.shape[:-1]
        or suffix_lse.shape != prefix_lse.shape
        or prefix.dtype != suffix.dtype
        or prefix_lse.dtype != torch.float32
        or suffix_lse.dtype != torch.float32
        or not (prefix.device == suffix.device == prefix_lse.device == suffix_lse.device)
    ):
        raise ValueError("MLU Attention partition shapes, dtypes or devices do not match")
    prefix_empty = prefix_lse.isneginf()
    suffix_empty = suffix_lse.isneginf()
    both_empty = prefix_empty & suffix_empty
    maximum = torch.maximum(prefix_lse, suffix_lse).masked_fill(both_empty, 0)
    a = (prefix_lse - maximum).exp()
    b = (suffix_lse - maximum).exp()
    # Avoid 0 * NaN when a vendor kernel leaves an empty partition undefined.
    p = prefix.float().masked_fill(prefix_empty[..., None], 0)
    s = suffix.float().masked_fill(suffix_empty[..., None], 0)
    norm = (a + b).masked_fill(both_empty, 1)
    return ((a[..., None] * p + b[..., None] * s) / norm[..., None]).to(prefix.dtype)


@torch.inference_mode()
def prefill_attention(
    query: torch.Tensor,
    key_pages: torch.Tensor,
    value_pages: torch.Tensor,
    block_ids: torch.Tensor,
    *,
    sequence_length: int,
    scale: float | None = None,
) -> torch.Tensor:
    """Causal Prefill for the uncached tail of a single sequence."""
    _validate_query(query, scale)
    if type(sequence_length) is not int or sequence_length < query.shape[0]:
        raise ValueError("MLU Prefill query must be a tail of the full sequence")
    key, value = _prefix_kv(query, key_pages, value_pages, block_ids, sequence_length)
    output, _ = _flash(query.unsqueeze(0), key, value, causal=True, scale=scale)
    return output[0]


@torch.inference_mode()
def decode_attention(
    query: torch.Tensor,
    key_pages: torch.Tensor,
    value_pages: torch.Tensor,
    block_ids: torch.Tensor,
    suffix_key: torch.Tensor,
    suffix_value: torch.Tensor,
    valid_rows: torch.Tensor,
    *,
    prefix_length: int,
    suffix_length: int,
    scale: float | None = None,
) -> torch.Tensor:
    """Attend to a shared prefix and private [width, KV heads, steps, dim] suffixes."""
    _validate_query(query, scale)
    width = query.shape[0]
    if (
        valid_rows.shape != (width,)
        or valid_rows.device != query.device
        or valid_rows.dtype != torch.bool
    ):
        raise ValueError("MLU Decode requires a device validity mask with one bit per Beam row")
    if suffix_key.ndim != 4 or suffix_value.ndim != 4:
        raise ValueError("MLU suffix KV must be [width, KV heads, steps, dim]")
    key_steps, val_steps = suffix_key.transpose(1, 2), suffix_value.transpose(1, 2)
    _validate_kv(query, key_steps, val_steps)
    if (
        type(suffix_length) is not int
        or not 0 <= suffix_length <= key_steps.shape[1]
        or key_steps.shape[0] != width
        or key_pages.ndim != 4
        or key_steps.shape[2] != key_pages.shape[2]
    ):
        raise ValueError("MLU Decode suffix length, width or KV head count does not match")
    key, value = _prefix_kv(query, key_pages, value_pages, block_ids, prefix_length)
    prefix = suffix = None
    if prefix_length:
        # All queries see the same immutable prompt, without replicating its KV.
        prefix_out, prefix_lse = _flash(query.unsqueeze(0), key, value, causal=False, scale=scale)
        prefix = (prefix_out[0], prefix_lse[0])
    if suffix_length:
        # Each Beam sees only its written suffix, including its current token.
        suffix_out, suffix_lse = _flash(
            query.unsqueeze(1),
            key_steps[:, :suffix_length],
            val_steps[:, :suffix_length],
            causal=False,
            scale=scale,
        )
        suffix = (suffix_out[:, 0], suffix_lse[:, 0])
    if prefix is not None and suffix is not None:
        output = merge_attention(*prefix, *suffix)
    elif prefix is not None:
        output = prefix[0]
    elif suffix is not None:
        output = suffix[0]
    else:
        output = torch.zeros_like(query)
    return output.masked_fill(~valid_rows[:, None, None], 0)
