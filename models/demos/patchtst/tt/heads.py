# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def forecasting_head(
    config,
    hidden_states,
    device=None,
    *,
    parameters,
):
    batch_size_or_channels, num_patches, d_model = hidden_states.shape

    flattened = ttnn.to_layout(hidden_states, ttnn.ROW_MAJOR_LAYOUT)
    flattened = ttnn.reshape(flattened, (batch_size_or_channels, num_patches * d_model))
    flattened = ttnn.to_layout(flattened, ttnn.TILE_LAYOUT)

    predictions = ttnn.linear(
        flattened,
        parameters.weight,
        bias=parameters.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )

    return predictions


def classification_head(
    config,
    hidden_states,
    device=None,
    *,
    parameters,
):
    batch_size, num_patches, d_model = hidden_states.shape

    pooled = ttnn.mean(hidden_states, dim=1)

    logits = ttnn.linear(
        pooled,
        parameters.weight,
        bias=parameters.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )

    return logits


def regression_head(
    config,
    hidden_states,
    device=None,
    *,
    parameters,
):
    batch_size, num_patches, d_model = hidden_states.shape

    pooled = ttnn.mean(hidden_states, dim=1)

    output = ttnn.linear(
        pooled,
        parameters.weight,
        bias=parameters.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )

    return output


def pretraining_head(
    config,
    hidden_states,
    device=None,
    *,
    parameters,
):
    batch_size, num_patches, d_model = hidden_states.shape

    output = ttnn.linear(
        hidden_states,
        parameters.weight,
        bias=parameters.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )

    return output
