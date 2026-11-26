# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-slot reorder primitive for the logical, contiguous suffix KV layout."""

from __future__ import annotations

import torch

from .constraints.selection import LOGIT_DTYPES


@torch.inference_mode()
def reorder_suffix_(
    cache: torch.Tensor,
    scratch: torch.Tensor,
    parents: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    length: int,
) -> None:
    """Gather [W, H, S, D] history through non-overlapping preallocated scratch.

    Only the supplied request's slot and ``[0, length)`` suffix are touched.
    The caller owns stream ordering and provides valid parent indices for
    active rows. No parent indices or masks are read back to the Host.
    """
    if (
        cache.ndim != 4
        or cache.shape != scratch.shape
        or cache.dtype not in LOGIT_DTYPES
        or cache.dtype != scratch.dtype
        or not (cache.is_contiguous() and scratch.is_contiguous())
        or cache.untyped_storage().data_ptr() == scratch.untyped_storage().data_ptr()
    ):
        raise ValueError(
            "MLU suffix KV requires separate contiguous cache and scratch of one shape"
        )
    if (
        parents.shape != (cache.shape[0],)
        or parents.dtype != torch.int32
        or valid_mask.shape != parents.shape
        or valid_mask.dtype != torch.bool
        or not (cache.device == scratch.device == parents.device == valid_mask.device)
    ):
        raise ValueError(
            "MLU suffix KV requires one parent and validity bit per row on the cache device"
        )
    if type(length) is not int or not 0 <= length <= cache.shape[2]:
        raise ValueError("MLU suffix KV length is outside the cache capacity")
    if length == 0:
        return
    source = cache[:, :, :length, :]
    snapshot = scratch[:, :, :length, :]
    safe_parents = parents.to(torch.long).masked_fill(~valid_mask, 0)
    torch.index_select(source, 0, safe_parents, out=snapshot)
    snapshot.masked_fill_(~valid_mask[:, None, None, None], 0)
    source.copy_(snapshot)
