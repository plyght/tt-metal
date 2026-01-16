# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def channel_attention(
    config,
    hidden_states,
    device=None,
    *,
    parameters,
):
    batch_size_times_channels, num_patches, d_model = hidden_states.shape
    num_channels = config.num_input_channels

    hidden_states = ttnn.reshape(hidden_states, (batch_size_times_channels // num_channels, num_channels, d_model))

    channel_embeddings = ttnn.mean(hidden_states, dim=1, keepdim=True)

    num_heads = config.num_attention_heads
    head_size = d_model // num_heads

    query = ttnn.linear(
        channel_embeddings,
        parameters.q_proj.weight,
        bias=parameters.q_proj.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )
    query = ttnn.to_layout(query, ttnn.ROW_MAJOR_LAYOUT)
    query = ttnn.reshape(query, (batch_size_times_channels // num_channels, 1, num_heads, head_size))
    query = ttnn.to_layout(query, ttnn.TILE_LAYOUT)
    query = ttnn.permute(query, (0, 2, 1, 3))

    key = ttnn.linear(
        channel_embeddings,
        parameters.k_proj.weight,
        bias=parameters.k_proj.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )
    key = ttnn.to_layout(key, ttnn.ROW_MAJOR_LAYOUT)
    key = ttnn.reshape(key, (batch_size_times_channels // num_channels, 1, num_heads, head_size))
    key = ttnn.to_layout(key, ttnn.TILE_LAYOUT)
    key = ttnn.permute(key, (0, 2, 3, 1))

    value = ttnn.linear(
        hidden_states,
        parameters.v_proj.weight,
        bias=parameters.v_proj.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )
    value = ttnn.to_layout(value, ttnn.ROW_MAJOR_LAYOUT)
    value = ttnn.reshape(value, (batch_size_times_channels // num_channels, num_channels, num_heads, head_size))
    value = ttnn.to_layout(value, ttnn.TILE_LAYOUT)
    value = ttnn.permute(value, (0, 2, 1, 3))

    attention_scores = ttnn.matmul(query, key)
    attention_scores = attention_scores * (1 / (head_size**0.5))
    attention_probs = ttnn.softmax(attention_scores, dim=-1)

    context_layer = ttnn.matmul(attention_probs, value)
    context_layer = ttnn.permute(context_layer, (0, 2, 1, 3))
    context_layer = ttnn.to_layout(context_layer, ttnn.ROW_MAJOR_LAYOUT)
    context_layer = ttnn.reshape(context_layer, (batch_size_times_channels // num_channels, num_channels, d_model))
    context_layer = ttnn.to_layout(context_layer, ttnn.TILE_LAYOUT)

    output = ttnn.linear(
        context_layer,
        parameters.out_proj.weight,
        bias=parameters.out_proj.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )

    output = ttnn.reshape(output, (batch_size_times_channels, num_patches, d_model))

    return output
