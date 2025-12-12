# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn


class PatchTSTMemoryConfig:
    def __init__(self, device, num_cores=None):
        self.device = device
        self.num_cores = num_cores or device.core_grid.x * device.core_grid.y

        self.core_grid = device.core_grid

    def get_patch_embedding_config(self, batch_size, num_patches, d_model):
        shard_strategy = ttnn.ShardStrategy.HEIGHT
        shard_orientation = ttnn.ShardOrientation.ROW_MAJOR

        shard_grid = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.core_grid.x - 1, self.core_grid.y - 1))}
        )

        shard_spec = ttnn.ShardSpec(
            shard_grid,
            (batch_size * num_patches // self.num_cores, d_model),
            shard_orientation,
            False,
        )

        memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec
        )

        return memory_config

    def get_attention_config(self, batch_size, num_heads, seq_len, head_dim):
        shard_strategy = ttnn.ShardStrategy.HEIGHT
        shard_orientation = ttnn.ShardOrientation.ROW_MAJOR

        shard_grid = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.core_grid.x - 1, self.core_grid.y - 1))}
        )

        shard_spec = ttnn.ShardSpec(
            shard_grid,
            (batch_size * num_heads * seq_len // self.num_cores, head_dim),
            shard_orientation,
            False,
        )

        memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec
        )

        return memory_config

    def get_ffn_config(self, batch_size, seq_len, hidden_dim):
        shard_strategy = ttnn.ShardStrategy.HEIGHT
        shard_orientation = ttnn.ShardOrientation.ROW_MAJOR

        shard_grid = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.core_grid.x - 1, self.core_grid.y - 1))}
        )

        shard_spec = ttnn.ShardSpec(
            shard_grid,
            (batch_size * seq_len // self.num_cores, hidden_dim),
            shard_orientation,
            False,
        )

        memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec
        )

        return memory_config

    def get_head_config(self, batch_size, output_dim):
        memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1
        )

        return memory_config

    def get_interleaved_config(self):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1
        )

    def get_dram_config(self):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM
        )


def create_memory_config(device):
    return PatchTSTMemoryConfig(device)
