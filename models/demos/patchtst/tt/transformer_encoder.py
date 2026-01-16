# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import torch
import ttnn


def transformer_encoder_attention(
    config: object,
    hidden_states: ttnn.Tensor,
    attention_mask: Optional[ttnn.Tensor] = None,
    device: Optional[ttnn.Device] = None,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    Multi-head self-attention mechanism for transformer encoder.

    Args:
        config: PatchTSTConfig with num_attention_heads and model dimensions.
        hidden_states: Input tensor of shape (batch, seq_len, hidden_size).
        attention_mask: Optional attention mask for masking positions.
        device: Optional TTNN device for hardware acceleration.
        parameters: Parameters containing Q/K/V projection and output projection weights.

    Returns:
        Attention output tensor of shape (batch, seq_len, hidden_size).
    """
    if config is None:
        raise ValueError("config cannot be None")
    if hidden_states is None:
        raise ValueError("hidden_states cannot be None")
    if parameters is None:
        raise ValueError("parameters cannot be None")

    if len(hidden_states.shape) != 3:
        raise ValueError(
            f"Expected hidden_states to have 3 dimensions [batch_size, sequence_size, hidden_size], got {len(hidden_states.shape)} dimensions with shape {hidden_states.shape}"
        )

    num_heads = config.num_attention_heads
    if num_heads is None or num_heads <= 0:
        raise ValueError(f"config.num_attention_heads must be > 0, got {num_heads}")

    batch_size, sequence_size, hidden_size = hidden_states.shape

    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if sequence_size <= 0:
        raise ValueError(f"sequence_size must be > 0, got {sequence_size}")
    if hidden_size <= 0:
        raise ValueError(f"hidden_size must be > 0, got {hidden_size}")

    if hidden_size % num_heads != 0:
        raise ValueError(f"hidden_size ({hidden_size}) must be evenly divisible by num_attention_heads ({num_heads})")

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
    config: object,
    hidden_states: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    Position-wise feed-forward network with GELU activation.

    Args:
        config: PatchTSTConfig with ffn_dim parameter.
        hidden_states: Input tensor of shape (batch, seq_len, hidden_size).
        device: Optional TTNN device for hardware acceleration.
        parameters: Parameters containing fc1 and fc2 weights and biases.

    Returns:
        Feed-forward output tensor of shape (batch, seq_len, hidden_size).
    """
    if config is None:
        raise ValueError("config cannot be None")
    if hidden_states is None:
        raise ValueError("hidden_states cannot be None")
    if parameters is None:
        raise ValueError("parameters cannot be None")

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
    config: object,
    hidden_states: ttnn.Tensor,
    attention_mask: Optional[ttnn.Tensor] = None,
    device: Optional[ttnn.Device] = None,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    Single transformer encoder layer with attention and feed-forward sublayers.

    Applies pre-normalization with residual connections.

    Args:
        config: PatchTSTConfig with model architecture settings.
        hidden_states: Input tensor of shape (batch, seq_len, hidden_size).
        attention_mask: Optional attention mask for masking positions.
        device: Optional TTNN device for hardware acceleration.
        parameters: Layer parameters including attention, FFN, and normalization weights.

    Returns:
        Layer output tensor of shape (batch, seq_len, hidden_size).
    """
    if config is None:
        raise ValueError("config cannot be None")
    if hidden_states is None:
        raise ValueError("hidden_states cannot be None")
    if parameters is None:
        raise ValueError("parameters cannot be None")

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
    config: object,
    hidden_states: ttnn.Tensor,
    attention_mask: Optional[ttnn.Tensor] = None,
    device: Optional[ttnn.Device] = None,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    Stack of transformer encoder layers.

    Args:
        config: PatchTSTConfig with num_hidden_layers parameter.
        hidden_states: Input tensor of shape (batch, seq_len, hidden_size).
        attention_mask: Optional attention mask for masking positions.
        device: Optional TTNN device for hardware acceleration.
        parameters: Parameters containing all layer weights.

    Returns:
        Encoder output tensor of shape (batch, seq_len, hidden_size).
    """
    if config is None:
        raise ValueError("config cannot be None")
    if hidden_states is None:
        raise ValueError("hidden_states cannot be None")
    if parameters is None:
        raise ValueError("parameters cannot be None")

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
