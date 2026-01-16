# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import torch
import ttnn


def forecasting_head(
    config: object,
    hidden_states: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    Linear projection head for multi-horizon time series forecasting.

    Args:
        config: PatchTSTConfig with prediction_length parameter.
        hidden_states: Encoder output of shape (batch_or_channels, num_patches, d_model).
        device: Optional TTNN device for hardware acceleration.
        parameters: Head parameters containing weight and bias.

    Returns:
        Forecast tensor of shape (batch_or_channels, prediction_length).
    """
    if config is None:
        raise ValueError("config cannot be None")
    if hidden_states is None:
        raise ValueError("hidden_states cannot be None")
    if parameters is None:
        raise ValueError("parameters cannot be None")

    if len(hidden_states.shape) != 3:
        raise ValueError(
            f"Expected hidden_states to have 3 dimensions [batch_size_or_channels, num_patches, d_model], got {len(hidden_states.shape)} dimensions with shape {hidden_states.shape}"
        )

    batch_size_or_channels, num_patches, d_model = hidden_states.shape

    if batch_size_or_channels <= 0:
        raise ValueError(f"batch_size_or_channels must be > 0, got {batch_size_or_channels}")
    if num_patches <= 0:
        raise ValueError(f"num_patches must be > 0, got {num_patches}")
    if d_model <= 0:
        raise ValueError(f"d_model must be > 0, got {d_model}")

    prediction_length = config.prediction_length
    if prediction_length is None or prediction_length <= 0:
        raise ValueError(f"config.prediction_length must be > 0, got {prediction_length}")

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
    config: object,
    hidden_states: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    Classification head with mean pooling over sequence dimension.

    Args:
        config: PatchTSTConfig with num_targets (number of classes).
        hidden_states: Encoder output of shape (batch, num_patches, d_model).
        device: Optional TTNN device for hardware acceleration.
        parameters: Head parameters containing weight and bias.

    Returns:
        Classification logits of shape (batch, num_targets).
    """
    if config is None:
        raise ValueError("config cannot be None")
    if hidden_states is None:
        raise ValueError("hidden_states cannot be None")
    if parameters is None:
        raise ValueError("parameters cannot be None")

    if len(hidden_states.shape) != 3:
        raise ValueError(
            f"Expected hidden_states to have 3 dimensions [batch_size, num_patches, d_model], got {len(hidden_states.shape)} dimensions with shape {hidden_states.shape}"
        )

    batch_size, num_patches, d_model = hidden_states.shape

    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if num_patches <= 0:
        raise ValueError(f"num_patches must be > 0, got {num_patches}")
    if d_model <= 0:
        raise ValueError(f"d_model must be > 0, got {d_model}")

    num_labels = config.num_targets
    if num_labels is None or num_labels <= 0:
        raise ValueError(f"config.num_targets must be > 0, got {num_labels}")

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
    config: object,
    hidden_states: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    Regression head with mean pooling over sequence dimension.

    Args:
        config: PatchTSTConfig with num_targets (output dimension).
        hidden_states: Encoder output of shape (batch, num_patches, d_model).
        device: Optional TTNN device for hardware acceleration.
        parameters: Head parameters containing weight and bias.

    Returns:
        Regression output of shape (batch, num_targets).
    """
    if config is None:
        raise ValueError("config cannot be None")
    if hidden_states is None:
        raise ValueError("hidden_states cannot be None")
    if parameters is None:
        raise ValueError("parameters cannot be None")

    if len(hidden_states.shape) != 3:
        raise ValueError(
            f"Expected hidden_states to have 3 dimensions [batch_size, num_patches, d_model], got {len(hidden_states.shape)} dimensions with shape {hidden_states.shape}"
        )

    batch_size, num_patches, d_model = hidden_states.shape

    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if num_patches <= 0:
        raise ValueError(f"num_patches must be > 0, got {num_patches}")
    if d_model <= 0:
        raise ValueError(f"d_model must be > 0, got {d_model}")

    num_targets = config.num_targets
    if num_targets is None or num_targets <= 0:
        raise ValueError(f"config.num_targets must be > 0, got {num_targets}")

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
    config: object,
    hidden_states: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    Pre-training head for masked patch reconstruction.

    Projects encoder output back to patch dimension for reconstruction loss.

    Args:
        config: PatchTSTConfig with patch_length parameter.
        hidden_states: Encoder output of shape (batch, num_patches, d_model).
        device: Optional TTNN device for hardware acceleration.
        parameters: Head parameters containing weight and bias.

    Returns:
        Reconstructed patches of shape (batch, num_patches, patch_length).
    """
    if config is None:
        raise ValueError("config cannot be None")
    if hidden_states is None:
        raise ValueError("hidden_states cannot be None")
    if parameters is None:
        raise ValueError("parameters cannot be None")

    if len(hidden_states.shape) != 3:
        raise ValueError(
            f"Expected hidden_states to have 3 dimensions [batch_size, num_patches, d_model], got {len(hidden_states.shape)} dimensions with shape {hidden_states.shape}"
        )

    batch_size, num_patches, d_model = hidden_states.shape

    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if num_patches <= 0:
        raise ValueError(f"num_patches must be > 0, got {num_patches}")
    if d_model <= 0:
        raise ValueError(f"d_model must be > 0, got {d_model}")

    patch_length = config.patch_length
    if patch_length is None or patch_length <= 0:
        raise ValueError(f"config.patch_length must be > 0, got {patch_length}")

    output = ttnn.linear(
        hidden_states,
        parameters.weight,
        bias=parameters.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )

    return output
