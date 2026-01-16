# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn
from models.demos.patchtst.utils.device_utils import get_compute_kernel_config


def patch_value_embedding_optimized(
    config,
    patches,
    device=None,
    memory_config=None,
    *,
    parameters,
):
    batch_size, num_patches, patch_dim = patches.shape

    if memory_config is None:
        memory_config = ttnn.L1_MEMORY_CONFIG

    embeddings = ttnn.linear(
        patches,
        parameters.value_embedding.weight,
        bias=parameters.value_embedding.bias,
        memory_config=memory_config,
        dtype=ttnn.bfloat16,
        compute_kernel_config=get_compute_kernel_config(device),
    )

    return embeddings


def patch_value_embedding_channel_independent_optimized(
    config,
    patches,
    device=None,
    memory_config=None,
    *,
    parameters,
):
    batch_size_times_channels, num_patches, patch_length = patches.shape

    if memory_config is None:
        memory_config = ttnn.L1_MEMORY_CONFIG

    embeddings = ttnn.linear(
        patches,
        parameters.value_embedding.weight,
        bias=parameters.value_embedding.bias,
        memory_config=memory_config,
        dtype=ttnn.bfloat16,
        compute_kernel_config=get_compute_kernel_config(device),
    )

    return embeddings


def add_positional_encoding_optimized(
    config,
    embeddings,
    device=None,
    memory_config=None,
    *,
    parameters,
):
    batch_size, num_patches, d_model = embeddings.shape

    if memory_config is None:
        memory_config = ttnn.L1_MEMORY_CONFIG

    positional_encoding = parameters.positional_encoding
    positional_encoding = ttnn.to_layout(positional_encoding, ttnn.TILE_LAYOUT)

    positional_encoding = ttnn.slice(positional_encoding, [0, 0, 0], [1, num_patches, d_model])

    embeddings = ttnn.add(
        embeddings,
        positional_encoding,
        memory_config=memory_config,
    )

    return embeddings


def fused_patch_embed_and_position(
    config,
    patches,
    device=None,
    memory_config=None,
    *,
    parameters,
):
    embeddings = patch_value_embedding_optimized(
        config,
        patches,
        device=device,
        memory_config=memory_config,
        parameters=parameters,
    )

    embeddings = add_positional_encoding_optimized(
        config,
        embeddings,
        device=device,
        memory_config=memory_config,
        parameters=parameters,
    )

    return embeddings
