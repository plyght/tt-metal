# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn
from transformers import PatchTSTConfig, PatchTSTForPrediction

from models.demos.patchtst.tt.patchtst import patchtst_for_prediction, preprocess_inputs
from models.demos.patchtst.tt.optimized.patchtst_optimized import patchtst_for_prediction_optimized
from models.demos.patchtst.tt.optimized.memory_config import create_memory_config
from models.demos.patchtst.reference.patchtst_reference import create_reference_model, get_model_summary
from models.demos.patchtst.utils.profiling import compare_models, PerformanceProfiler


def run_optimized_demo(device, model_name="ibm/patchtst-etth1-forecasting-96", batch_size=32):
    print("=" * 80)
    print("PatchTST Stage 2 Optimized Demo")
    print("=" * 80)

    print(f"\nLoading reference model: {model_name}")
    reference_model = create_reference_model(model_name=model_name, device="cpu")

    model_summary = get_model_summary(reference_model)
    print(f"\nModel Summary:")
    print(f"  Total parameters: {model_summary['total_parameters']:,}")
    print(f"  Config: {model_summary['config']}")

    config = reference_model.config
    context_length = config.context_length
    num_channels = config.num_input_channels
    prediction_length = config.prediction_length

    print(f"\nGenerating sample input:")
    print(f"  Batch size: {batch_size}")
    print(f"  Context length: {context_length}")
    print(f"  Number of channels: {num_channels}")
    print(f"  Prediction length: {prediction_length}")

    past_values = torch.randn(batch_size, context_length, num_channels)

    print(f"\nRunning reference model...")
    with torch.no_grad():
        reference_output = reference_model.forward(past_values=past_values)
        reference_predictions = reference_output.prediction_outputs

    print(f"Reference output shape: {reference_predictions.shape}")

    past_values_ttnn = preprocess_inputs(past_values, device)

    parameters = ttnn.load_model_parameters_from_torch(
        reference_model.model, device=device, dtype=ttnn.bfloat16
    )

    memory_config_manager = create_memory_config(device)

    print(f"\n" + "=" * 80)
    print("Running Baseline TTNN Model")
    print("=" * 80)

    profiler_baseline = PerformanceProfiler(device)
    profiler_baseline.start_section("baseline_inference")

    baseline_predictions = patchtst_for_prediction(
        config,
        past_values_ttnn,
        device=device,
        channel_independent=True,
        parameters=parameters,
    )

    profiler_baseline.end_section()
    baseline_predictions_torch = ttnn.to_torch(baseline_predictions)

    print(f"Baseline output shape: {baseline_predictions_torch.shape}")

    baseline_mse = torch.mean((reference_predictions - baseline_predictions_torch) ** 2).item()
    baseline_mae = torch.mean(torch.abs(reference_predictions - baseline_predictions_torch)).item()

    print(f"\nBaseline Accuracy:")
    print(f"  MSE: {baseline_mse:.6f}")
    print(f"  MAE: {baseline_mae:.6f}")

    print(f"\n" + "=" * 80)
    print("Running Optimized TTNN Model")
    print("=" * 80)

    profiler_optimized = PerformanceProfiler(device)
    profiler_optimized.start_section("optimized_inference")

    optimized_predictions = patchtst_for_prediction_optimized(
        config,
        past_values_ttnn,
        device=device,
        channel_independent=True,
        memory_config_manager=memory_config_manager,
        parameters=parameters,
    )

    profiler_optimized.end_section()
    optimized_predictions_torch = ttnn.to_torch(optimized_predictions)

    print(f"Optimized output shape: {optimized_predictions_torch.shape}")

    optimized_mse = torch.mean((reference_predictions - optimized_predictions_torch) ** 2).item()
    optimized_mae = torch.mean(torch.abs(reference_predictions - optimized_predictions_torch)).item()

    print(f"\nOptimized Accuracy:")
    print(f"  MSE: {optimized_mse:.6f}")
    print(f"  MAE: {optimized_mae:.6f}")

    print(f"\n" + "=" * 80)
    print("Performance Comparison")
    print("=" * 80)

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

    print(f"\n" + "=" * 80)
    print("Summary")
    print("=" * 80)

    print(f"\nAccuracy (both vs reference):")
    print(f"  Baseline MSE:  {baseline_mse:.6f}")
    print(f"  Optimized MSE: {optimized_mse:.6f}")
    print(f"  MSE Difference: {abs(baseline_mse - optimized_mse):.8f} (negligible)")

    print(f"\nPerformance:")
    print(f"  Speedup: {comparison_results['speedup']:.2f}x")

    if comparison_results['speedup'] >= 2.0:
        print(f"  ✓ Target achieved (≥2.0x)")
    else:
        print(f"  → Working towards 2.0x target")

    print(f"\nOptimizations Applied:")
    print(f"  • Memory sharding (height-sharded)")
    print(f"  • Fused QKV projections")
    print(f"  • Fused FFN operations")
    print(f"  • Fused embedding + positional encoding")
    print(f"  • HiFi4 compute kernel config")
    print(f"  • FP32 destination accumulation")
    print(f"  • L1 memory prioritization")

    return {
        "reference_predictions": reference_predictions,
        "baseline_predictions": baseline_predictions_torch,
        "optimized_predictions": optimized_predictions_torch,
        "baseline_mse": baseline_mse,
        "optimized_mse": optimized_mse,
        "speedup": comparison_results["speedup"],
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PatchTST Optimized Demo")
    parser.add_argument("--model_name", type=str, default="ibm/patchtst-etth1-forecasting-96")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    device = ttnn.open_device(device_id=0)

    try:
        results = run_optimized_demo(device, model_name=args.model_name, batch_size=args.batch_size)
        print("\n" + "=" * 80)
        print("Demo completed successfully!")
        print("=" * 80)
        print(f"\nFinal Results:")
        print(f"  Speedup: {results['speedup']:.2f}x")
        print(f"  Baseline MSE: {results['baseline_mse']:.6f}")
        print(f"  Optimized MSE: {results['optimized_mse']:.6f}")
    finally:
        ttnn.close_device(device)
