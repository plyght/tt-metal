# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import math
import ttnn


def create_sinusoidal_positional_encoding(max_len, d_model, device=None):
    position = torch.arange(max_len).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

    pe = torch.zeros(1, max_len, d_model)
    pe[0, :, 0::2] = torch.sin(position * div_term)
    pe[0, :, 1::2] = torch.cos(position * div_term)

    if device:
        pe_ttnn = ttnn.from_torch(
            pe,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        return pe_ttnn
    else:
        return pe


def create_learnable_positional_encoding(max_len, d_model, device=None):
    pe = torch.randn(1, max_len, d_model) * 0.02

    if device:
        pe_ttnn = ttnn.from_torch(
            pe,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        return pe_ttnn
    else:
        return pe
