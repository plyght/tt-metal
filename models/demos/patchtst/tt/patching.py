# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import torch
import ttnn


def patchify(
    config: object,
    past_values: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
) -> ttnn.Tensor:
    """
    Convert time series into patches (subseries segments) for transformer processing.

    Args:
        config: PatchTSTConfig with patch_length and patch_stride parameters.
        past_values: Time series tensor of shape (batch, seq_len, channels).
        device: Optional TTNN device for hardware acceleration.

    Returns:
        Patches tensor of shape (batch, num_patches, patch_length*channels).
    """
    if config is None:
        raise ValueError("config cannot be None")
    if past_values is None:
        raise ValueError("past_values cannot be None")

    if len(past_values.shape) != 3:
        raise ValueError(
            f"Expected past_values to have 3 dimensions [batch_size, sequence_length, num_channels], got {len(past_values.shape)} dimensions with shape {past_values.shape}"
        )

    batch_size, sequence_length, num_channels = past_values.shape

    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if sequence_length <= 0:
        raise ValueError(f"sequence_length must be > 0, got {sequence_length}")
    if num_channels <= 0:
        raise ValueError(f"num_channels must be > 0, got {num_channels}")

    patch_length = config.patch_length
    patch_stride = config.patch_stride

    if patch_length is None or patch_length <= 0:
        raise ValueError(f"config.patch_length must be > 0, got {patch_length}")
    if patch_stride is None or patch_stride <= 0:
        raise ValueError(f"config.patch_stride must be > 0, got {patch_stride}")
    if sequence_length < patch_length:
        raise ValueError(f"sequence_length ({sequence_length}) must be >= patch_length ({patch_length})")

    num_patches = (sequence_length - patch_length) // patch_stride + 1

    patches = ttnn.to_layout(past_values, ttnn.ROW_MAJOR_LAYOUT)

    patch_list = []
    for i in range(num_patches):
        start_idx = i * patch_stride
        end_idx = start_idx + patch_length
        patch = ttnn.slice(patches, [0, start_idx, 0], [batch_size, end_idx, num_channels])
        patch = ttnn.reshape(patch, (batch_size, 1, patch_length * num_channels))
        patch_list.append(patch)

    if len(patch_list) > 1:
        patches_output = ttnn.concat(patch_list, dim=1)
    else:
        patches_output = patch_list[0]

    patches_output = ttnn.to_layout(patches_output, ttnn.TILE_LAYOUT)

    return patches_output


def patchify_channel_independent(
    config: object,
    past_values: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
) -> ttnn.Tensor:
    """
    Convert time series into patches with channel-independent processing.

    Each channel is patchified separately and stacked, enabling parallel processing
    with shared transformer weights across channels.

    Args:
        config: PatchTSTConfig with patch_length and patch_stride parameters.
        past_values: Time series tensor of shape (batch, seq_len, channels).
        device: Optional TTNN device for hardware acceleration.

    Returns:
        Patches tensor of shape (batch*channels, num_patches, patch_length).
    """
    if config is None:
        raise ValueError("config cannot be None")
    if past_values is None:
        raise ValueError("past_values cannot be None")

    if len(past_values.shape) != 3:
        raise ValueError(
            f"Expected past_values to have 3 dimensions [batch_size, sequence_length, num_channels], got {len(past_values.shape)} dimensions with shape {past_values.shape}"
        )

    batch_size, sequence_length, num_channels = past_values.shape

    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if sequence_length <= 0:
        raise ValueError(f"sequence_length must be > 0, got {sequence_length}")
    if num_channels <= 0:
        raise ValueError(f"num_channels must be > 0, got {num_channels}")

    patch_length = config.patch_length
    patch_stride = config.patch_stride

    if patch_length is None or patch_length <= 0:
        raise ValueError(f"config.patch_length must be > 0, got {patch_length}")
    if patch_stride is None or patch_stride <= 0:
        raise ValueError(f"config.patch_stride must be > 0, got {patch_stride}")
    if sequence_length < patch_length:
        raise ValueError(f"sequence_length ({sequence_length}) must be >= patch_length ({patch_length})")

    num_patches = (sequence_length - patch_length) // patch_stride + 1

    patches = ttnn.to_layout(past_values, ttnn.ROW_MAJOR_LAYOUT)
    patches = ttnn.permute(patches, (0, 2, 1))

    channel_patches = []
    for c in range(num_channels):
        channel_data = ttnn.slice(patches, [0, c, 0], [batch_size, c + 1, sequence_length])
        channel_data = ttnn.squeeze(channel_data, 1)

        patch_list = []
        for i in range(num_patches):
            start_idx = i * patch_stride
            end_idx = start_idx + patch_length
            patch = ttnn.slice(channel_data, [0, start_idx], [batch_size, end_idx])
            patch = ttnn.reshape(patch, (batch_size, 1, patch_length))
            patch_list.append(patch)

        if len(patch_list) > 1:
            channel_patch = ttnn.concat(patch_list, dim=1)
        else:
            channel_patch = patch_list[0]

        channel_patch = ttnn.reshape(channel_patch, (batch_size, num_patches, patch_length))
        channel_patches.append(channel_patch)

    if len(channel_patches) > 1:
        patches_output = ttnn.concat(channel_patches, dim=0)
    else:
        patches_output = channel_patches[0]

    patches_output = ttnn.to_layout(patches_output, ttnn.TILE_LAYOUT)

    return patches_output
