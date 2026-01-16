# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn
from transformers import PatchTSTConfig

from models.demos.patchtst.tt.patchtst import patchtst_for_prediction, preprocess_inputs
from models.demos.patchtst.tt.optimized.patchtst_optimized import patchtst_for_prediction_optimized
from models.demos.patchtst.tt.optimized.memory_config import create_memory_config
from models.demos.patchtst.reference.patchtst_reference import create_reference_model
from models.demos.patchtst.utils.profiling import benchmark_model, compare_models, generate_performance_report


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


def test_optimized_accuracy(device, config):
    model_name = "ibm/patchtst-etth1-forecasting-96"
    reference_model = create_reference_model(model_name=model_name, device="cpu")
    config = reference_model.config

    batch_size = 2
    past_values = torch.randn(batch_size, config.context_length, config.num_input_channels)

    with torch.no_grad():
        reference_output = reference_model.forward(past_values=past_values)
        reference_predictions = reference_output.prediction_outputs

    past_values_ttnn = preprocess_inputs(past_values, device)

    parameters = ttnn.load_model_parameters_from_torch(
        reference_model.model, device=device, dtype=ttnn.bfloat16
    )

    memory_config_manager = create_memory_config(device)

    optimized_predictions = patchtst_for_prediction_optimized(
        config,
        past_values_ttnn,
        device=device,
        channel_independent=True,
        memory_config_manager=memory_config_manager,
        parameters=parameters,
    )

    optimized_predictions_torch = ttnn.to_torch(optimized_predictions)

    mse = torch.mean((reference_predictions - optimized_predictions_torch) ** 2).item()
    correlation = torch.corrcoef(
        torch.stack([reference_predictions.flatten(), optimized_predictions_torch.flatten()])
    )[0, 1].item()

    print(f"\nOptimized Model Accuracy:")
    print(f"  MSE: {mse:.6f}")
    print(f"  Correlation: {correlation:.6f}")

    assert mse < 0.01, f"MSE too high: {mse}"
    assert correlation > 0.90, f"Correlation too low: {correlation}"


def test_optimized_vs_baseline_throughput(device, config):
    model_name = "ibm/patchtst-etth1-forecasting-96"
    reference_model = create_reference_model(model_name=model_name, device="cpu")
    config = reference_model.config

    batch_size = 32
    past_values = torch.randn(batch_size, config.context_length, config.num_input_channels)
    past_values_ttnn = preprocess_inputs(past_values, device)

    parameters = ttnn.load_model_parameters_from_torch(
        reference_model.model, device=device, dtype=ttnn.bfloat16
    )

    memory_config_manager = create_memory_config(device)

    def baseline_fn(input_data):
        return patchtst_for_prediction(
            config, input_data, device=device, channel_independent=True, parameters=parameters
        )

    def optimized_fn(input_data):
        return patchtst_for_prediction_optimized(
            config,
            input_data,
            device=device,
            channel_independent=True,
            memory_config_manager=memory_config_manager,
            parameters=parameters,
        )

    comparison_results = compare_models(
        baseline_fn,
        optimized_fn,
        past_values_ttnn,
        device,
        model1_name="Baseline",
        model2_name="Optimized",
        num_iterations=50,
    )

    speedup = comparison_results["speedup"]
    print(f"\nSpeedup: {speedup:.2f}x")

    assert speedup > 1.0, f"Optimized model should be faster than baseline, got {speedup:.2f}x"


def test_optimized_multi_batch_benchmark(device, config):
    model_name = "ibm/patchtst-etth1-forecasting-96"
    reference_model = create_reference_model(model_name=model_name, device="cpu")
    config = reference_model.config

    max_batch_size = 64
    past_values = torch.randn(max_batch_size, config.context_length, config.num_input_channels)
    past_values_ttnn = preprocess_inputs(past_values, device)

    parameters = ttnn.load_model_parameters_from_torch(
        reference_model.model, device=device, dtype=ttnn.bfloat16
    )

    memory_config_manager = create_memory_config(device)

    def baseline_fn(input_data):
        return patchtst_for_prediction(
            config, input_data, device=device, channel_independent=True, parameters=parameters
        )

    def optimized_fn(input_data):
        return patchtst_for_prediction_optimized(
            config,
            input_data,
            device=device,
            channel_independent=True,
            memory_config_manager=memory_config_manager,
            parameters=parameters,
        )

    print("\nBenchmarking Baseline Implementation:")
    baseline_results = benchmark_model(
        baseline_fn,
        past_values_ttnn,
        device,
        num_warmup=10,
        num_iterations=50,
        batch_sizes=[1, 8, 16, 32],
    )

    print("\nBenchmarking Optimized Implementation:")
    optimized_results = benchmark_model(
        optimized_fn,
        past_values_ttnn,
        device,
        num_warmup=10,
        num_iterations=50,
        batch_sizes=[1, 8, 16, 32],
    )

    generate_performance_report(
        config,
        baseline_results,
        optimized_results,
        output_path="models/demos/patchtst/performance_report.md",
    )

    for batch_size in [1, 32]:
        optimized_throughput = optimized_results[batch_size]["throughput_seq_per_sec"]
        baseline_throughput = baseline_results[batch_size]["throughput_seq_per_sec"]

        print(f"\nBatch {batch_size}:")
        print(f"  Baseline throughput: {baseline_throughput:.2f} seq/s")
        print(f"  Optimized throughput: {optimized_throughput:.2f} seq/s")
        print(f"  Speedup: {optimized_throughput / baseline_throughput:.2f}x")


if __name__ == "__main__":
    pytest.main([__file__])
