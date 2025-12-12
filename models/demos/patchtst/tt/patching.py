# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def patchify(
    config,
    past_values,
    device=None,
):
    batch_size, sequence_length, num_channels = past_values.shape
    patch_length = config.patch_length
    patch_stride = config.patch_stride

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
    config,
    past_values,
    device=None,
):
    batch_size, sequence_length, num_channels = past_values.shape
    patch_length = config.patch_length
    patch_stride = config.patch_stride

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
