# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def fused_qkv_projection(
    config,
    hidden_states,
    device=None,
    memory_config=None,
    *,
    parameters,
):
    num_heads = config.num_attention_heads
    batch_size, sequence_size, hidden_size = hidden_states.shape
    head_size = hidden_size // num_heads

    if memory_config is None:
        memory_config = ttnn.L1_MEMORY_CONFIG

    compute_kernel_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )

    query = ttnn.linear(
        hidden_states,
        parameters.self_attn.q_proj.weight,
        bias=parameters.self_attn.q_proj.bias,
        memory_config=memory_config,
        dtype=ttnn.bfloat16,
        compute_kernel_config=compute_kernel_config,
    )
    query = ttnn.to_layout(query, ttnn.ROW_MAJOR_LAYOUT)
    query = ttnn.reshape(query, (batch_size, sequence_size, num_heads, head_size))
    query = ttnn.to_layout(query, ttnn.TILE_LAYOUT)
    query = ttnn.permute(query, (0, 2, 1, 3))

    key = ttnn.linear(
        hidden_states,
        parameters.self_attn.k_proj.weight,
        bias=parameters.self_attn.k_proj.bias,
        memory_config=memory_config,
        dtype=ttnn.bfloat16,
        compute_kernel_config=compute_kernel_config,
    )
    key = ttnn.to_layout(key, ttnn.ROW_MAJOR_LAYOUT)
    key = ttnn.reshape(key, (batch_size, sequence_size, num_heads, head_size))
    key = ttnn.to_layout(key, ttnn.TILE_LAYOUT)
    key = ttnn.permute(key, (0, 2, 3, 1))

    value = ttnn.linear(
        hidden_states,
        parameters.self_attn.v_proj.weight,
        bias=parameters.self_attn.v_proj.bias,
        memory_config=memory_config,
        dtype=ttnn.bfloat16,
        compute_kernel_config=compute_kernel_config,
    )
    value = ttnn.to_layout(value, ttnn.ROW_MAJOR_LAYOUT)
    value = ttnn.reshape(value, (batch_size, sequence_size, num_heads, head_size))
    value = ttnn.to_layout(value, ttnn.TILE_LAYOUT)
    value = ttnn.permute(value, (0, 2, 1, 3))

    return query, key, value


def transformer_encoder_attention_optimized(
    config,
    hidden_states,
    attention_mask=None,
    device=None,
    memory_config=None,
    *,
    parameters,
):
    num_heads = config.num_attention_heads
    batch_size, sequence_size, hidden_size = hidden_states.shape
    head_size = hidden_size // num_heads

    if memory_config is None:
        memory_config = ttnn.L1_MEMORY_CONFIG

    query, key, value = fused_qkv_projection(
        config,
        hidden_states,
        device=device,
        memory_config=memory_config,
        parameters=parameters,
    )

    attention_scores = ttnn.matmul(
        query,
        key,
        memory_config=memory_config,
        dtype=ttnn.bfloat16,
        compute_kernel_config=ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        ),
    )

    attention_scores = ttnn.multiply(
        attention_scores,
        1 / (head_size**0.5),
        memory_config=memory_config,
    )

    if attention_mask is not None:
        attention_scores = ttnn.add(attention_scores, attention_mask, memory_config=memory_config)

    attention_probs = ttnn.softmax(attention_scores, dim=-1, memory_config=memory_config)

    context_layer = ttnn.matmul(
        attention_probs,
        value,
        memory_config=memory_config,
        dtype=ttnn.bfloat16,
        compute_kernel_config=ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        ),
    )

    context_layer = ttnn.permute(context_layer, (0, 2, 1, 3))
    context_layer = ttnn.to_layout(context_layer, ttnn.ROW_MAJOR_LAYOUT)
    context_layer = ttnn.reshape(context_layer, (batch_size, sequence_size, hidden_size))
    context_layer = ttnn.to_layout(context_layer, ttnn.TILE_LAYOUT)

    output = ttnn.linear(
        context_layer,
        parameters.self_attn.out_proj.weight,
        bias=parameters.self_attn.out_proj.bias,
        memory_config=memory_config,
        dtype=ttnn.bfloat16,
        compute_kernel_config=ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        ),
    )

    return output


def fused_ffn(
    config,
    hidden_states,
    device=None,
    memory_config=None,
    *,
    parameters,
):
    if memory_config is None:
        memory_config = ttnn.L1_MEMORY_CONFIG

    compute_kernel_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )

    intermediate = ttnn.linear(
        hidden_states,
        parameters.fc1.weight,
        bias=parameters.fc1.bias,
        activation="gelu",
        memory_config=memory_config,
        dtype=ttnn.bfloat16,
        compute_kernel_config=compute_kernel_config,
    )

    output = ttnn.linear(
        intermediate,
        parameters.fc2.weight,
        bias=parameters.fc2.bias,
        memory_config=memory_config,
        dtype=ttnn.bfloat16,
        compute_kernel_config=compute_kernel_config,
    )

    return output


def transformer_encoder_layer_optimized(
    config,
    hidden_states,
    attention_mask=None,
    device=None,
    memory_config=None,
    *,
    parameters,
):
    norm_eps = 1e-5

    if memory_config is None:
        memory_config = ttnn.L1_MEMORY_CONFIG

    residual = hidden_states

    hidden_states = ttnn.layer_norm(
        hidden_states,
        weight=parameters.self_attn_layer_norm.weight,
        bias=parameters.self_attn_layer_norm.bias,
        epsilon=norm_eps,
        memory_config=memory_config,
    )

    attention_output = transformer_encoder_attention_optimized(
        config,
        hidden_states,
        attention_mask,
        device=device,
        memory_config=memory_config,
        parameters=parameters,
    )

    hidden_states = ttnn.add(residual, attention_output, memory_config=memory_config)

    residual = hidden_states

    hidden_states = ttnn.layer_norm(
        hidden_states,
        weight=parameters.final_layer_norm.weight,
        bias=parameters.final_layer_norm.bias,
        epsilon=norm_eps,
        memory_config=memory_config,
    )

    feedforward_output = fused_ffn(
        config,
        hidden_states,
        device=device,
        memory_config=memory_config,
        parameters=parameters,
    )

    output = ttnn.add(residual, feedforward_output, memory_config=memory_config)

    return output


def transformer_encoder_optimized(
    config,
    hidden_states,
    attention_mask=None,
    device=None,
    memory_config=None,
    *,
    parameters,
):
    encoder_output = hidden_states

    for layer_idx, layer_parameters in enumerate(parameters.layers):
        encoder_output = transformer_encoder_layer_optimized(
            config,
            encoder_output,
            attention_mask,
            device=device,
            memory_config=memory_config,
            parameters=layer_parameters,
        )

    return encoder_output
