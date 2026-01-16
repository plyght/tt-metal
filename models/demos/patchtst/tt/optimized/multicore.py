# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


class MultiCoreConfig:
    def __init__(self, device, max_cores=None):
        self.device = device
        self.core_grid = device.core_grid
        self.num_cores = max_cores or (self.core_grid.x * self.core_grid.y)

        self.available_cores = []
        for y in range(self.core_grid.y):
            for x in range(self.core_grid.x):
                self.available_cores.append((x, y))

    def get_core_range_for_channels(self, num_channels):
        cores_per_channel = max(1, self.num_cores // num_channels)

        channel_core_ranges = []
        for channel_idx in range(num_channels):
            start_core_idx = (channel_idx * cores_per_channel) % self.num_cores
            end_core_idx = min(start_core_idx + cores_per_channel, self.num_cores)

            start_x, start_y = self.available_cores[start_core_idx]
            end_x, end_y = self.available_cores[end_core_idx - 1]

            core_range = ttnn.CoreRange(
                ttnn.CoreCoord(start_x, start_y),
                ttnn.CoreCoord(end_x, end_y),
            )

            channel_core_ranges.append(core_range)

        return channel_core_ranges

    def get_core_range_for_heads(self, num_heads):
        cores_per_head = max(1, self.num_cores // num_heads)

        head_core_ranges = []
        for head_idx in range(num_heads):
            start_core_idx = (head_idx * cores_per_head) % self.num_cores
            end_core_idx = min(start_core_idx + cores_per_head, self.num_cores)

            start_x, start_y = self.available_cores[start_core_idx]
            end_x, end_y = self.available_cores[end_core_idx - 1]

            core_range = ttnn.CoreRange(
                ttnn.CoreCoord(start_x, start_y),
                ttnn.CoreCoord(end_x, end_y),
            )

            head_core_ranges.append(core_range)

        return head_core_ranges

    def get_all_cores_range(self):
        return ttnn.CoreRange(
            ttnn.CoreCoord(0, 0),
            ttnn.CoreCoord(self.core_grid.x - 1, self.core_grid.y - 1),
        )


def parallel_channel_processing(
    config,
    past_values,
    device,
    multicore_config,
    process_fn,
    *,
    parameters,
):
    batch_size, sequence_length, num_channels = past_values.shape

    channel_core_ranges = multicore_config.get_core_range_for_channels(num_channels)

    channel_outputs = []

    for channel_idx in range(num_channels):
        channel_data = ttnn.slice(
            past_values,
            [0, 0, channel_idx],
            [batch_size, sequence_length, channel_idx + 1],
        )

        channel_data = ttnn.squeeze(channel_data, 2)

        channel_output = process_fn(
            config,
            channel_data,
            device=device,
            parameters=parameters,
        )

        channel_outputs.append(channel_output)

    if len(channel_outputs) > 1:
        combined_output = ttnn.concat(channel_outputs, dim=2)
    else:
        combined_output = channel_outputs[0]

    return combined_output


def parallel_head_processing(
    config,
    hidden_states,
    device,
    multicore_config,
    *,
    parameters,
):
    batch_size, sequence_size, hidden_size = hidden_states.shape
    num_heads = config.num_attention_heads
    head_size = hidden_size // num_heads

    head_core_ranges = multicore_config.get_core_range_for_heads(num_heads)

    query = ttnn.linear(
        hidden_states,
        parameters.self_attn.q_proj.weight,
        bias=parameters.self_attn.q_proj.bias,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )
    query = ttnn.to_layout(query, ttnn.ROW_MAJOR_LAYOUT)
    query = ttnn.reshape(query, (batch_size, sequence_size, num_heads, head_size))
    query = ttnn.to_layout(query, ttnn.TILE_LAYOUT)

    key = ttnn.linear(
        hidden_states,
        parameters.self_attn.k_proj.weight,
        bias=parameters.self_attn.k_proj.bias,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )
    key = ttnn.to_layout(key, ttnn.ROW_MAJOR_LAYOUT)
    key = ttnn.reshape(key, (batch_size, sequence_size, num_heads, head_size))
    key = ttnn.to_layout(key, ttnn.TILE_LAYOUT)

    value = ttnn.linear(
        hidden_states,
        parameters.self_attn.v_proj.weight,
        bias=parameters.self_attn.v_proj.bias,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )
    value = ttnn.to_layout(value, ttnn.ROW_MAJOR_LAYOUT)
    value = ttnn.reshape(value, (batch_size, sequence_size, num_heads, head_size))
    value = ttnn.to_layout(value, ttnn.TILE_LAYOUT)

    head_outputs = []

    for head_idx in range(num_heads):
        query_head = ttnn.slice(
            query,
            [0, 0, head_idx, 0],
            [batch_size, sequence_size, head_idx + 1, head_size],
        )
        query_head = ttnn.squeeze(query_head, 2)

        key_head = ttnn.slice(
            key,
            [0, 0, head_idx, 0],
            [batch_size, sequence_size, head_idx + 1, head_size],
        )
        key_head = ttnn.squeeze(key_head, 2)

        value_head = ttnn.slice(
            value,
            [0, 0, head_idx, 0],
            [batch_size, sequence_size, head_idx + 1, head_size],
        )
        value_head = ttnn.squeeze(value_head, 2)

        attention_scores = ttnn.matmul(query_head, ttnn.transpose(key_head, -2, -1))
        attention_scores = attention_scores * (1 / (head_size**0.5))
        attention_probs = ttnn.softmax(attention_scores, dim=-1)

        head_output = ttnn.matmul(attention_probs, value_head)
        head_outputs.append(head_output)

    if len(head_outputs) > 1:
        combined_heads = ttnn.concat(head_outputs, dim=2)
    else:
        combined_heads = head_outputs[0]

    combined_heads = ttnn.to_layout(combined_heads, ttnn.ROW_MAJOR_LAYOUT)
    combined_heads = ttnn.reshape(combined_heads, (batch_size, sequence_size, hidden_size))
    combined_heads = ttnn.to_layout(combined_heads, ttnn.TILE_LAYOUT)

    output = ttnn.linear(
        combined_heads,
        parameters.self_attn.out_proj.weight,
        bias=parameters.self_attn.out_proj.bias,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )

    return output
