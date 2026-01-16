# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn
import time
from transformers import PatchTSTConfig

from models.demos.patchtst.tt.patchtst import patchtst_for_prediction, preprocess_inputs
from models.demos.patchtst.reference.patchtst_reference import create_reference_model


@pytest.fixture
def device():
    device = ttnn.open_device(device_id=0)
    yield device
    ttnn.close_device(device)


@pytest.fixture
def config():
    return PatchTSTConfig(
        num_input_channels=7,
        context_length=512,
        patch_length=16,
        patch_stride=8,
        d_model=128,
        num_attention_heads=4,
        num_hidden_layers=3,
        ffn_dim=256,
        prediction_length=96,
    )


def test_throughput(device, config):
    model_name = "ibm/patchtst-etth1-forecasting-96"
    reference_model = create_reference_model(model_name=model_name, device="cpu")
    config = reference_model.config

    batch_size = 32
    num_iterations = 100

    past_values = torch.randn(batch_size, config.context_length, config.num_input_channels)
    past_values_ttnn = preprocess_inputs(past_values, device)

    parameters = ttnn.load_model_parameters_from_torch(
        reference_model.model, device=device, dtype=ttnn.bfloat16
    )

    for _ in range(10):
        _ = patchtst_for_prediction(
            config,
            past_values_ttnn,
            device=device,
            channel_independent=True,
            parameters=parameters,
        )

    start_time = time.time()
    for _ in range(num_iterations):
        _ = patchtst_for_prediction(
            config,
            past_values_ttnn,
            device=device,
            channel_independent=True,
            parameters=parameters,
        )
    end_time = time.time()

    total_time = end_time - start_time
    total_sequences = num_iterations * batch_size
    throughput = total_sequences / total_time

    print(f"\nThroughput: {throughput:.2f} sequences/second")
    print(f"Total time: {total_time:.4f} seconds")
    print(f"Total sequences: {total_sequences}")

    assert throughput >= 150, f"Throughput target not met: {throughput:.2f} < 150 sequences/second"


def test_latency(device, config):
    model_name = "ibm/patchtst-etth1-forecasting-96"
    reference_model = create_reference_model(model_name=model_name, device="cpu")
    config = reference_model.config

    batch_size = 1
    num_iterations = 100

    past_values = torch.randn(batch_size, config.context_length, config.num_input_channels)
    past_values_ttnn = preprocess_inputs(past_values, device)

    parameters = ttnn.load_model_parameters_from_torch(
        reference_model.model, device=device, dtype=ttnn.bfloat16
    )

    for _ in range(10):
        _ = patchtst_for_prediction(
            config,
            past_values_ttnn,
            device=device,
            channel_independent=True,
            parameters=parameters,
        )

    latencies = []
    for _ in range(num_iterations):
        start_time = time.time()
        _ = patchtst_for_prediction(
            config,
            past_values_ttnn,
            device=device,
            channel_independent=True,
            parameters=parameters,
        )
        end_time = time.time()
        latencies.append((end_time - start_time) * 1000)

    avg_latency = sum(latencies) / len(latencies)
    min_latency = min(latencies)
    max_latency = max(latencies)

    print(f"\nLatency (ms):")
    print(f"  Average: {avg_latency:.2f}")
    print(f"  Min: {min_latency:.2f}")
    print(f"  Max: {max_latency:.2f}")

    assert avg_latency < 40, f"Latency target not met: {avg_latency:.2f}ms > 40ms"


if __name__ == "__main__":
    pytest.main([__file__])
