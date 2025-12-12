# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def transformer_encoder_attention(
    config,
    hidden_states,
    attention_mask=None,
    device=None,
    *,
    parameters,
):
    num_heads = config.num_attention_heads
    batch_size, sequence_size, hidden_size = hidden_states.shape
    head_size = hidden_size // num_heads

    query = ttnn.linear(
        hidden_states,
        parameters.self_attn.q_proj.weight,
        bias=parameters.self_attn.q_proj.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )
    query = ttnn.to_layout(query, ttnn.ROW_MAJOR_LAYOUT)
    query = ttnn.reshape(query, (batch_size, sequence_size, num_heads, head_size))
    query = ttnn.to_layout(query, ttnn.TILE_LAYOUT)
    query = ttnn.permute(query, (0, 2, 1, 3))

    key = ttnn.linear(
        hidden_states,
        parameters.self_attn.k_proj.weight,
        bias=parameters.self_attn.k_proj.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )
    key = ttnn.to_layout(key, ttnn.ROW_MAJOR_LAYOUT)
    key = ttnn.reshape(key, (batch_size, sequence_size, num_heads, head_size))
    key = ttnn.to_layout(key, ttnn.TILE_LAYOUT)
    key = ttnn.permute(key, (0, 2, 3, 1))

    value = ttnn.linear(
        hidden_states,
        parameters.self_attn.v_proj.weight,
        bias=parameters.self_attn.v_proj.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )
    value = ttnn.to_layout(value, ttnn.ROW_MAJOR_LAYOUT)
    value = ttnn.reshape(value, (batch_size, sequence_size, num_heads, head_size))
    value = ttnn.to_layout(value, ttnn.TILE_LAYOUT)
    value = ttnn.permute(value, (0, 2, 1, 3))

    attention_scores = ttnn.matmul(query, key)
    attention_scores = attention_scores * (1 / (head_size**0.5))

    if attention_mask is not None:
        attention_scores = attention_scores + attention_mask

    attention_probs = ttnn.softmax(attention_scores, dim=-1)

    context_layer = ttnn.matmul(attention_probs, value)
    context_layer = ttnn.permute(context_layer, (0, 2, 1, 3))
    context_layer = ttnn.to_layout(context_layer, ttnn.ROW_MAJOR_LAYOUT)
    context_layer = ttnn.reshape(context_layer, (batch_size, sequence_size, hidden_size))
    context_layer = ttnn.to_layout(context_layer, ttnn.TILE_LAYOUT)

    output = ttnn.linear(
        context_layer,
        parameters.self_attn.out_proj.weight,
        bias=parameters.self_attn.out_proj.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )

    return output


def transformer_encoder_feedforward(
    config,
    hidden_states,
    device=None,
    *,
    parameters,
):
    intermediate = ttnn.linear(
        hidden_states,
        parameters.fc1.weight,
        bias=parameters.fc1.bias,
        activation="gelu",
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )

    output = ttnn.linear(
        intermediate,
        parameters.fc2.weight,
        bias=parameters.fc2.bias,
        core_grid=device.core_grid if device else None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )

    return output


def transformer_encoder_layer(
    config,
    hidden_states,
    attention_mask=None,
    device=None,
    *,
    parameters,
):
    norm_eps = 1e-5

    residual = hidden_states
    hidden_states = ttnn.layer_norm(
        hidden_states,
        weight=parameters.self_attn_layer_norm.weight,
        bias=parameters.self_attn_layer_norm.bias,
        epsilon=norm_eps,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    attention_output = transformer_encoder_attention(
        config,
        hidden_states,
        attention_mask,
        device=device,
        parameters=parameters,
    )

    hidden_states = residual + attention_output

    residual = hidden_states
    hidden_states = ttnn.layer_norm(
        hidden_states,
        weight=parameters.final_layer_norm.weight,
        bias=parameters.final_layer_norm.bias,
        epsilon=norm_eps,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    feedforward_output = transformer_encoder_feedforward(
        config,
        hidden_states,
        device=device,
        parameters=parameters,
    )

    output = residual + feedforward_output

    return output


def transformer_encoder(
    config,
    hidden_states,
    attention_mask=None,
    device=None,
    *,
    parameters,
):
    encoder_output = hidden_states

    for layer_idx, layer_parameters in enumerate(parameters.layers):
        encoder_output = transformer_encoder_layer(
            config,
            encoder_output,
            attention_mask,
            device=device,
            parameters=layer_parameters,
        )

    return encoder_output
