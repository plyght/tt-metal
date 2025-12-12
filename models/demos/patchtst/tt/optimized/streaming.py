# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn
from collections import deque


class StreamingInferenceState:
    def __init__(self, config, device):
        self.config = config
        self.device = device

        self.context_length = config.context_length
        self.patch_length = config.patch_length
        self.patch_stride = config.patch_stride
        self.num_channels = config.num_input_channels

        self.buffer = deque(maxlen=self.context_length)

        self.patch_buffer = []

    def add_timestep(self, timestep_data):
        if timestep_data.shape[0] != self.num_channels:
            raise ValueError(
                f"Expected {self.num_channels} channels, got {timestep_data.shape[0]}"
            )

        self.buffer.append(timestep_data)

    def is_ready(self):
        return len(self.buffer) >= self.context_length

    def get_context_window(self):
        if not self.is_ready():
            return None

        context_data = torch.stack(list(self.buffer), dim=0)

        return context_data.unsqueeze(0)

    def reset(self):
        self.buffer.clear()
        self.patch_buffer = []


def streaming_forecast(
    config,
    streaming_state,
    device,
    memory_config=None,
    *,
    parameters,
):
    if not streaming_state.is_ready():
        return None

    past_values = streaming_state.get_context_window()

    past_values_ttnn = ttnn.from_torch(
        past_values,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config or ttnn.L1_MEMORY_CONFIG,
    )

    from models.demos.patchtst.tt.optimized.patchtst_optimized import patchtst_for_prediction_optimized
    from models.demos.patchtst.tt.optimized.memory_config import create_memory_config

    memory_config_manager = create_memory_config(device)

    predictions = patchtst_for_prediction_optimized(
        config,
        past_values_ttnn,
        device=device,
        channel_independent=True,
        memory_config_manager=memory_config_manager,
        parameters=parameters,
    )

    predictions_torch = ttnn.to_torch(predictions)

    return predictions_torch


def incremental_patching(
    config,
    new_timestep,
    patch_buffer,
    device,
):
    patch_length = config.patch_length

    patch_buffer.append(new_timestep)

    if len(patch_buffer) >= patch_length:
        patch_data = torch.stack(patch_buffer[:patch_length], dim=0)

        patch_data = patch_data.unsqueeze(0)

        patch_data_ttnn = ttnn.from_torch(
            patch_data,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )

        patch_buffer.pop(0)

        return patch_data_ttnn

    return None


class StreamingPipeline:
    def __init__(self, config, device, parameters):
        self.config = config
        self.device = device
        self.parameters = parameters

        self.state = StreamingInferenceState(config, device)

        self.prediction_buffer = deque(maxlen=config.prediction_length)

    def process_timestep(self, timestep_data):
        self.state.add_timestep(timestep_data)

        if self.state.is_ready():
            predictions = streaming_forecast(
                self.config,
                self.state,
                self.device,
                parameters=self.parameters,
            )

            if predictions is not None:
                for t in range(predictions.shape[1]):
                    self.prediction_buffer.append(predictions[0, t, :])

                return predictions

        return None

    def get_next_prediction(self):
        if len(self.prediction_buffer) > 0:
            return self.prediction_buffer.popleft()

        return None

    def reset(self):
        self.state.reset()
        self.prediction_buffer.clear()
