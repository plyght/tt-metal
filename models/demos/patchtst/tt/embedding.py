# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import torch
import ttnn


def patch_value_embedding(
    config: object,
    patches: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    Project patches to embedding space through linear transformation.

    Args:
        config: PatchTSTConfig with model dimensions.
        patches: Patch tensor of shape (batch, num_patches, patch_dim).
        device: Optional TTNN device for hardware acceleration.
        parameters: Parameters containing value_embedding weights and biases.

    Returns:
        Embeddings tensor of shape (batch, num_patches, d_model).
    """
    if config is None:
        raise ValueError("config cannot be None")
    if patches is None:
        raise ValueError("patches cannot be None")
    if parameters is None:
        raise ValueError("parameters cannot be None")

    if len(patches.shape) != 3:
        raise ValueError(
            f"Expected patches to have 3 dimensions [batch_size, num_patches, patch_dim], got {len(patches.shape)} dimensions with shape {patches.shape}"
        )

    batch_size, num_patches, patch_dim = patches.shape

    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if num_patches <= 0:
        raise ValueError(f"num_patches must be > 0, got {num_patches}")
    if patch_dim <= 0:
        raise ValueError(f"patch_dim must be > 0, got {patch_dim}")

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
    config: object,
    patches: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    Project patches to embedding space for channel-independent processing.

    Uses shared embedding weights across all channels.

    Args:
        config: PatchTSTConfig with model dimensions and num_input_channels.
        patches: Patch tensor of shape (batch*channels, num_patches, patch_length).
        device: Optional TTNN device for hardware acceleration.
        parameters: Parameters containing value_embedding weights and biases.

    Returns:
        Embeddings tensor of shape (batch*channels, num_patches, d_model).
    """
    if config is None:
        raise ValueError("config cannot be None")
    if patches is None:
        raise ValueError("patches cannot be None")
    if parameters is None:
        raise ValueError("parameters cannot be None")

    if len(patches.shape) != 3:
        raise ValueError(
            f"Expected patches to have 3 dimensions [batch_size_times_channels, num_patches, patch_length], got {len(patches.shape)} dimensions with shape {patches.shape}"
        )

    batch_size_times_channels, num_patches, patch_length = patches.shape
    num_channels = config.num_input_channels

    if batch_size_times_channels <= 0:
        raise ValueError(f"batch_size_times_channels must be > 0, got {batch_size_times_channels}")
    if num_patches <= 0:
        raise ValueError(f"num_patches must be > 0, got {num_patches}")
    if patch_length <= 0:
        raise ValueError(f"patch_length must be > 0, got {patch_length}")
    if num_channels is None or num_channels <= 0:
        raise ValueError(f"config.num_input_channels must be > 0, got {num_channels}")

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
    config: object,
    embeddings: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    Add positional encodings to patch embeddings.

    Args:
        config: PatchTSTConfig with model dimensions.
        embeddings: Embedding tensor of shape (batch, num_patches, d_model).
        device: Optional TTNN device for hardware acceleration.
        parameters: Parameters containing positional_encoding tensor.

    Returns:
        Embeddings with positional encoding added, shape (batch, num_patches, d_model).
    """
    if config is None:
        raise ValueError("config cannot be None")
    if embeddings is None:
        raise ValueError("embeddings cannot be None")
    if parameters is None:
        raise ValueError("parameters cannot be None")

    if len(embeddings.shape) != 3:
        raise ValueError(
            f"Expected embeddings to have 3 dimensions [batch_size, num_patches, d_model], got {len(embeddings.shape)} dimensions with shape {embeddings.shape}"
        )

    batch_size, num_patches, d_model = embeddings.shape

    positional_encoding = parameters.positional_encoding
    positional_encoding = ttnn.to_layout(positional_encoding, ttnn.TILE_LAYOUT)

    positional_encoding = ttnn.slice(positional_encoding, [0, 0, 0], [1, num_patches, d_model])

    embeddings = embeddings + positional_encoding

    return embeddings


def add_cls_token(
    config: object,
    embeddings: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    Prepend CLS token to embeddings for classification tasks.

    Args:
        config: PatchTSTConfig with model dimensions.
        embeddings: Embedding tensor of shape (batch, num_patches, d_model).
        device: Optional TTNN device for hardware acceleration.
        parameters: Parameters containing cls_token.

    Returns:
        Embeddings with CLS token prepended, shape (batch, num_patches+1, d_model).
    """
    if config is None:
        raise ValueError("config cannot be None")
    if embeddings is None:
        raise ValueError("embeddings cannot be None")
    if parameters is None:
        raise ValueError("parameters cannot be None")

    if len(embeddings.shape) != 3:
        raise ValueError(
            f"Expected embeddings to have 3 dimensions [batch_size, num_patches, d_model], got {len(embeddings.shape)} dimensions with shape {embeddings.shape}"
        )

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
