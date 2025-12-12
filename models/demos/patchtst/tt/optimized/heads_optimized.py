# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def forecasting_head_optimized(
    config,
    hidden_states,
    device=None,
    memory_config=None,
    *,
    parameters,
):
    batch_size_or_channels, num_patches, d_model = hidden_states.shape

    if memory_config is None:
        memory_config = ttnn.L1_MEMORY_CONFIG

    flattened = ttnn.to_layout(hidden_states, ttnn.ROW_MAJOR_LAYOUT)
    flattened = ttnn.reshape(flattened, (batch_size_or_channels, num_patches * d_model))
    flattened = ttnn.to_layout(flattened, ttnn.TILE_LAYOUT)

    predictions = ttnn.linear(
        flattened,
        parameters.weight,
        bias=parameters.bias,
        memory_config=memory_config,
        dtype=ttnn.bfloat16,
        compute_kernel_config=ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        ),
    )

    return predictions


def classification_head_optimized(
    config,
    hidden_states,
    device=None,
    memory_config=None,
    *,
    parameters,
):
    batch_size, num_patches, d_model = hidden_states.shape

    if memory_config is None:
        memory_config = ttnn.L1_MEMORY_CONFIG

    pooled = ttnn.mean(hidden_states, dim=1, memory_config=memory_config)

    logits = ttnn.linear(
        pooled,
        parameters.weight,
        bias=parameters.bias,
        memory_config=memory_config,
        dtype=ttnn.bfloat16,
        compute_kernel_config=ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        ),
    )

    return logits


def regression_head_optimized(
    config,
    hidden_states,
    device=None,
    memory_config=None,
    *,
    parameters,
):
    batch_size, num_patches, d_model = hidden_states.shape

    if memory_config is None:
        memory_config = ttnn.L1_MEMORY_CONFIG

    pooled = ttnn.mean(hidden_states, dim=1, memory_config=memory_config)

    output = ttnn.linear(
        pooled,
        parameters.weight,
        bias=parameters.bias,
        memory_config=memory_config,
        dtype=ttnn.bfloat16,
        compute_kernel_config=ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        ),
    )

    return output
