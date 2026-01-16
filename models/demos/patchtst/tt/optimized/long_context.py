# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def chunked_attention(
    config,
    query,
    key,
    value,
    attention_mask=None,
    chunk_size=256,
    device=None,
    memory_config=None,
):
    batch_size, num_heads, seq_len, head_dim = query.shape

    if memory_config is None:
        memory_config = ttnn.L1_MEMORY_CONFIG

    num_chunks = (seq_len + chunk_size - 1) // chunk_size

    output_chunks = []

    for chunk_idx in range(num_chunks):
        chunk_start = chunk_idx * chunk_size
        chunk_end = min(chunk_start + chunk_size, seq_len)

        query_chunk = ttnn.slice(
            query,
            [0, 0, chunk_start, 0],
            [batch_size, num_heads, chunk_end, head_dim],
        )

        attention_scores = ttnn.matmul(
            query_chunk,
            key,
            memory_config=memory_config,
            dtype=ttnn.bfloat16,
        )

        attention_scores = ttnn.multiply(
            attention_scores,
            1 / (head_dim**0.5),
            memory_config=memory_config,
        )

        if attention_mask is not None:
            mask_chunk = ttnn.slice(
                attention_mask,
                [0, 0, chunk_start, 0],
                [batch_size, num_heads, chunk_end, seq_len],
            )
            attention_scores = ttnn.add(attention_scores, mask_chunk, memory_config=memory_config)

        attention_probs = ttnn.softmax(attention_scores, dim=-1, memory_config=memory_config)

        output_chunk = ttnn.matmul(
            attention_probs,
            value,
            memory_config=memory_config,
            dtype=ttnn.bfloat16,
        )

        output_chunks.append(output_chunk)

    if len(output_chunks) > 1:
        output = ttnn.concat(output_chunks, dim=2)
    else:
        output = output_chunks[0]

    return output


def sparse_attention_mask(seq_len, window_size=256, device=None):
    mask = torch.zeros(seq_len, seq_len)

    for i in range(seq_len):
        start = max(0, i - window_size // 2)
        end = min(seq_len, i + window_size // 2 + 1)
        mask[i, start:end] = 1.0

    mask = mask.unsqueeze(0).unsqueeze(0)

    mask = (1.0 - mask) * -10000.0

    if device:
        mask_ttnn = ttnn.from_torch(
            mask,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        return mask_ttnn

    return mask


def long_context_patching(
    config,
    past_values,
    max_patches=512,
    device=None,
):
    batch_size, sequence_length, num_channels = past_values.shape

    patch_length = config.patch_length
    patch_stride = config.patch_stride

    num_patches = (sequence_length - patch_length) // patch_stride + 1

    if num_patches <= max_patches:
        from models.demos.patchtst.tt.patching import patchify
        return patchify(config, past_values, device=device)

    adaptive_stride = (sequence_length - patch_length) // (max_patches - 1)
    adaptive_stride = max(adaptive_stride, 1)

    patches = ttnn.to_layout(past_values, ttnn.ROW_MAJOR_LAYOUT)

    patch_list = []
    for i in range(max_patches):
        start_idx = i * adaptive_stride
        end_idx = start_idx + patch_length

        if end_idx > sequence_length:
            break

        patch = ttnn.slice(patches, [0, start_idx, 0], [batch_size, end_idx, num_channels])
        patch = ttnn.reshape(patch, (batch_size, 1, patch_length * num_channels))
        patch_list.append(patch)

    if len(patch_list) > 1:
        patches_output = ttnn.concat(patch_list, dim=1)
    else:
        patches_output = patch_list[0]

    patches_output = ttnn.to_layout(patches_output, ttnn.TILE_LAYOUT)

    return patches_output


def hierarchical_patching(
    config,
    past_values,
    device=None,
):
    batch_size, sequence_length, num_channels = past_values.shape

    patch_length = config.patch_length

    coarse_patches = long_context_patching(
        config,
        past_values,
        max_patches=256,
        device=device,
    )

    fine_stride = max(1, sequence_length // 512)
    downsampled_values = past_values[:, ::fine_stride, :]

    fine_patches = long_context_patching(
        config,
        downsampled_values,
        max_patches=256,
        device=device,
    )

    combined_patches = ttnn.concat([coarse_patches, fine_patches], dim=1)

    return combined_patches
