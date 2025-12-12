# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def random_masking(
    config,
    patch_embeddings,
    mask_ratio=0.4,
    device=None,
):
    batch_size, num_patches, d_model = patch_embeddings.shape

    mask = torch.rand(batch_size, num_patches) < mask_ratio
    mask_expanded = mask.unsqueeze(-1).expand(batch_size, num_patches, d_model)

    mask_value = torch.zeros(d_model)

    if device:
        mask_expanded_ttnn = ttnn.from_torch(
            mask_expanded.float(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        mask_value_ttnn = ttnn.from_torch(
            mask_value,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )

        masked_embeddings = ttnn.where(mask_expanded_ttnn, mask_value_ttnn, patch_embeddings)
    else:
        masked_embeddings = torch.where(mask_expanded, mask_value, patch_embeddings)

    return masked_embeddings, mask


def forecast_masking(
    config,
    patch_embeddings,
    num_forecast_patches=1,
    device=None,
):
    batch_size, num_patches, d_model = patch_embeddings.shape

    mask = torch.zeros(batch_size, num_patches, dtype=torch.bool)
    mask[:, -num_forecast_patches:] = True
    mask_expanded = mask.unsqueeze(-1).expand(batch_size, num_patches, d_model)

    mask_value = torch.zeros(d_model)

    if device:
        mask_expanded_ttnn = ttnn.from_torch(
            mask_expanded.float(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        mask_value_ttnn = ttnn.from_torch(
            mask_value,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )

        masked_embeddings = ttnn.where(mask_expanded_ttnn, mask_value_ttnn, patch_embeddings)
    else:
        masked_embeddings = torch.where(mask_expanded, mask_value, patch_embeddings)

    return masked_embeddings, mask
