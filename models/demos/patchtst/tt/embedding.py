# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def patch_value_embedding(
    config,
    patches,
    device=None,
    *,
    parameters,
):
    batch_size, num_patches, patch_dim = patches.shape

    embeddings = ttnn.linear(
        patches,
        parameters.value_embedding.weight,
        bias=parameters.value_embedding.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )

    return embeddings


def patch_value_embedding_channel_independent(
    config,
    patches,
    device=None,
    *,
    parameters,
):
    batch_size_times_channels, num_patches, patch_length = patches.shape
    num_channels = config.num_input_channels

    embeddings = ttnn.linear(
        patches,
        parameters.value_embedding.weight,
        bias=parameters.value_embedding.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )

    return embeddings


def add_positional_encoding(
    config,
    embeddings,
    device=None,
    *,
    parameters,
):
    batch_size, num_patches, d_model = embeddings.shape

    positional_encoding = parameters.positional_encoding
    positional_encoding = ttnn.to_layout(positional_encoding, ttnn.TILE_LAYOUT)

    positional_encoding = ttnn.slice(
        positional_encoding, [0, 0, 0], [1, num_patches, d_model]
    )

    embeddings = embeddings + positional_encoding

    return embeddings


def add_cls_token(
    config,
    embeddings,
    device=None,
    *,
    parameters,
):
    batch_size, num_patches, d_model = embeddings.shape

    cls_token = parameters.cls_token
    cls_token = ttnn.to_layout(cls_token, ttnn.TILE_LAYOUT)
    
    cls_token_expanded = ttnn.reshape(cls_token, (1, 1, d_model))
    
    cls_tokens = []
    for _ in range(batch_size):
        cls_tokens.append(cls_token_expanded)
    
    if len(cls_tokens) > 1:
        cls_token_batch = ttnn.concat(cls_tokens, dim=0)
    else:
        cls_token_batch = cls_tokens[0]
    
    embeddings_with_cls = ttnn.concat([cls_token_batch, embeddings], dim=1)
    
    return embeddings_with_cls
