# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Select batch-invariant BF16 down projection for the compact OneRec profile."""

from __future__ import annotations

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class CompactFFNDownInvariant(TorchDispatchMode):
    def __init__(self, op, flag, rows: int, intermediate_size: int, hidden_size: int):
        super().__init__()
        self.op = op
        self.flag_index = len(op._schema.arguments) - 1
        self.flag_name = flag.name
        self.flag_default = flag.default_value
        self.input_shape = (rows, intermediate_size)
        self.weight_shape = (hidden_size, intermediate_size)
        self.calls = 0
        self.flag_updates = 0

    @classmethod
    def create(
        cls, rows: int, intermediate_size: int, hidden_size: int
    ) -> CompactFFNDownInvariant | None:
        packet = getattr(torch.ops.torch_mlu_ops, "matmul_aot_inductor", None)
        op = getattr(packet, "default", None)
        if op is None:
            return None
        flag = op._schema.arguments[-1]
        if "batch_invariant" not in flag.name or str(flag.type) != "bool":
            return None
        return cls(op, flag, rows, intermediate_size, hidden_size)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not self.op or len(args) < 2:
            return func(*args, **kwargs)

        activation, weight = args[:2]
        if (
            activation.shape != self.input_shape
            or weight.shape != self.weight_shape
            or activation.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
            or activation.device.type != "mlu"
        ):
            return func(*args, **kwargs)

        self.calls += 1
        index = self.flag_index
        if len(args) > index:
            self.flag_updates += not args[index]
            args = (*args[:index], True, *args[index + 1 :])
        else:
            self.flag_updates += not kwargs.get(self.flag_name, self.flag_default)
            kwargs = {**kwargs, self.flag_name: True}
        return func(*args, **kwargs)
