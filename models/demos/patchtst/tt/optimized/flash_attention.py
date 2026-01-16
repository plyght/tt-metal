# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn
from models.demos.patchtst.utils.device_utils import get_compute_kernel_config


def flash_attention_forward(
    config,
    query,
    key,
    value,
    attention_mask=None,
    device=None,
    memory_config=None,
    block_size=256,
):
    """
    Flash Attention forward pass with memory-efficient block processing.

    Args:
        config: Model configuration
        query: Query tensor [batch_size, num_heads, seq_len, head_dim]
        key: Key tensor [batch_size, num_heads, head_dim, seq_len]
        value: Value tensor [batch_size, num_heads, seq_len, head_dim]
        attention_mask: Optional attention mask
        device: TTNN device
        memory_config: Memory configuration for tensors
        block_size: Block size for Flash Attention. Smaller values reduce memory but may
                   decrease performance. Must be <= sequence length. Default: 256.

    Returns:
        Attention output tensor [batch_size, num_heads, seq_len, head_dim]
    """
    batch_size, num_heads, seq_len, head_dim = query.shape

    if memory_config is None:
        memory_config = ttnn.L1_MEMORY_CONFIG

    scale = 1.0 / (head_dim**0.5)
    num_blocks = (seq_len + block_size - 1) // block_size

    output_blocks = []

    for block_idx in range(num_blocks):
        block_start = block_idx * block_size
        block_end = min(block_start + block_size, seq_len)

        query_block = ttnn.slice(
            query,
            [0, 0, block_start, 0],
            [batch_size, num_heads, block_end, head_dim],
        )

        scores = ttnn.matmul(
            query_block,
            key,
            memory_config=memory_config,
            dtype=ttnn.bfloat16,
        )

        scores = ttnn.multiply(scores, scale, memory_config=memory_config)

        if attention_mask is not None:
            mask_block = ttnn.slice(
                attention_mask,
                [0, 0, block_start, 0],
                [batch_size, num_heads, block_end, seq_len],
            )
            scores = ttnn.add(scores, mask_block, memory_config=memory_config)

        attention_weights = ttnn.softmax(scores, dim=-1, memory_config=memory_config)

        output_block = ttnn.matmul(
            attention_weights,
            value,
            memory_config=memory_config,
            dtype=ttnn.bfloat16,
        )

        output_blocks.append(output_block)

    if len(output_blocks) > 1:
        output = ttnn.concat(output_blocks, dim=2)
    else:
        output = output_blocks[0]

    return output


def flash_attention_optimized(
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

    flash_attention_block_size = getattr(config, "flash_attention_block_size", 256)
    block_size = min(flash_attention_block_size, sequence_size)

    compute_kernel_config = get_compute_kernel_config(device)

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

    context_layer = flash_attention_forward(
        config,
        query,
        key,
        value,
        attention_mask=attention_mask,
        device=device,
        memory_config=memory_config,
        block_size=block_size,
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
        compute_kernel_config=compute_kernel_config,
    )

    return output
