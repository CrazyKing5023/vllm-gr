# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Preserve the vendor BF16 RMSNorm geometry for small compact Decode steps."""

from contextlib import nullcontext

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_SMALL_RMS_NORM_ROWS = 512


def _has_read_only_inputs(op, indices: tuple[int, int]) -> bool:
    schema = op._schema
    return all(schema.arguments[index].alias_info is None for index in indices) and all(
        result.alias_info is None for result in schema.returns
    )


class _ReferenceRMSNormRows(TorchDispatchMode):
    def __init__(self, rows: int, reference_rows: int) -> None:
        super().__init__()
        self.rows = rows
        self.padding = reference_rows - rows
        self.alloc_op = torch.ops.torch_mlu_ops.fused_layernorm_alloc.default
        self.out_op = torch.ops.torch_mlu_ops.fused_layernorm.default
        self._input_buffers: dict[
            tuple[int, torch.Size, torch.dtype, torch.device], torch.Tensor
        ] = {}
        # Restrict reuse to the checked compact shape and read-only vendor
        # inputs. An output alias could outlive the next padding call.
        compact_256 = rows == 256 and reference_rows == 512
        self._reuse_alloc_inputs = compact_256 and _has_read_only_inputs(self.alloc_op, (0, 1))
        self._reuse_out_inputs = compact_256 and _has_read_only_inputs(self.out_op, (0, 2))

    def _pad(self, tensor: torch.Tensor | None, slot: int | None = None) -> torch.Tensor | None:
        if tensor is None:
            return None
        key = None
        if (
            slot is not None
            and tensor.device.type == "mlu"
            and tensor.ndim in (2, 3)
            and tensor.shape[0] == self.rows
        ):
            key = (slot, tensor.shape, tensor.dtype, tensor.device)
            cached = self._input_buffers.get(key)
            if cached is not None:
                # The previous same-stream vendor launch only read this
                # buffer, so its padded rows are still zero.
                cached[: self.rows].copy_(tensor)
                return cached

        if tensor.device.type == "mlu" and tensor.ndim in (2, 3) and tensor.is_contiguous():
            padded = torch.nn.functional.pad(tensor.flatten(1), (0, 0, 0, self.padding))
            padded = padded.view(tensor.shape[0] + self.padding, *tensor.shape[1:])
        else:
            zeros = tensor.new_zeros((self.padding, *tensor.shape[1:]))
            padded = torch.cat((tensor, zeros), dim=0)
        if key is not None:
            self._input_buffers[key] = padded
        return padded

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is self.alloc_op and len(args) > 6 and args[6] == "rmsnorm":
            x, residual, *options = args
            if x.dtype == torch.bfloat16 and x.shape[0] == self.rows:
                reuse = self._reuse_alloc_inputs
                outputs = func(
                    self._pad(x, 0 if reuse else None),
                    self._pad(residual, 1 if reuse else None),
                    *options,
                    **kwargs,
                )
                return [output[: self.rows] if output is not None else None for output in outputs]
        elif func is self.out_op and len(args) > 10 and args[10] == "rmsnorm":
            x, output, residual, *options = args
            if x.dtype == torch.bfloat16 and x.shape[0] == self.rows:
                # The out overload writes these destinations in place.
                residual_out, scale_out, normed_out = options[4:7]
                padded_outputs = tuple(
                    self._pad(value) for value in (output, residual_out, scale_out, normed_out)
                )
                padded_output, *padded_aux = padded_outputs
                reuse = self._reuse_out_inputs
                result = func(
                    self._pad(x, 0 if reuse else None),
                    padded_output,
                    self._pad(residual, 1 if reuse else None),
                    *options[:4],
                    *padded_aux,
                    *options[7:],
                    **kwargs,
                )
                for value, padded in zip(
                    (output, residual_out, scale_out, normed_out), padded_outputs, strict=True
                ):
                    if value is not None:
                        assert padded is not None
                        value.copy_(padded[: self.rows])
                return result
        return func(*args, **kwargs)


def preserve_compact_rms_norm(rows: int, reference_rows: int):
    # The vendor's small-row RMSNorm can round BF16 differently after compaction.
    if rows < _SMALL_RMS_NORM_ROWS and rows < reference_rows:
        return _ReferenceRMSNormRows(rows, reference_rows)
    return nullcontext()
