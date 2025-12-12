# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn
from transformers import PatchTSTConfig

from models.demos.patchtst.tt.patchtst import preprocess_inputs
from models.demos.patchtst.tt.optimized.patchtst_stage3 import patchtst_for_prediction_stage3
from models.demos.patchtst.tt.optimized.streaming import StreamingPipeline, StreamingInferenceState
from models.demos.patchtst.tt.optimized.multicore import MultiCoreConfig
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


def test_flash_attention_accuracy(device, config):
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

    predictions = patchtst_for_prediction_stage3(
        config,
        past_values_ttnn,
        device=device,
        use_flash_attention=True,
        use_multicore=False,
        use_long_context=False,
        parameters=parameters,
    )

    predictions_torch = ttnn.to_torch(predictions)

    mse = torch.mean((reference_predictions - predictions_torch) ** 2).item()
    correlation = torch.corrcoef(
        torch.stack([reference_predictions.flatten(), predictions_torch.flatten()])
    )[0, 1].item()

    print(f"\nFlash Attention Accuracy:")
    print(f"  MSE: {mse:.6f}")
    print(f"  Correlation: {correlation:.6f}")

    assert mse < 0.02, f"MSE too high with Flash Attention: {mse}"
    assert correlation > 0.85, f"Correlation too low with Flash Attention: {correlation}"


def test_multicore_processing(device, config):
    model_name = "ibm/patchtst-etth1-forecasting-96"
    reference_model = create_reference_model(model_name=model_name, device="cpu")
    config = reference_model.config

    batch_size = 8
    past_values = torch.randn(batch_size, config.context_length, config.num_input_channels)

    past_values_ttnn = preprocess_inputs(past_values, device)

    parameters = ttnn.load_model_parameters_from_torch(
        reference_model.model, device=device, dtype=ttnn.bfloat16
    )

    multicore_config = MultiCoreConfig(device)

    print(f"\nMulticore Config:")
    print(f"  Core grid: {multicore_config.core_grid}")
    print(f"  Total cores: {multicore_config.num_cores}")

    predictions = patchtst_for_prediction_stage3(
        config,
        past_values_ttnn,
        device=device,
        use_flash_attention=False,
        use_multicore=True,
        use_long_context=False,
        parameters=parameters,
    )

    predictions_torch = ttnn.to_torch(predictions)

    print(f"Predictions shape: {predictions_torch.shape}")
    assert predictions_torch.shape == (batch_size, config.prediction_length, config.num_input_channels)


def test_long_context_support(device, config):
    model_name = "ibm/patchtst-etth1-forecasting-96"
    reference_model = create_reference_model(model_name=model_name, device="cpu")
    config = reference_model.config

    batch_size = 1
    long_context_length = 1024
    past_values = torch.randn(batch_size, long_context_length, config.num_input_channels)

    past_values_ttnn = preprocess_inputs(past_values, device)

    parameters = ttnn.load_model_parameters_from_torch(
        reference_model.model, device=device, dtype=ttnn.bfloat16
    )

    predictions = patchtst_for_prediction_stage3(
        config,
        past_values_ttnn,
        device=device,
        use_flash_attention=True,
        use_multicore=False,
        use_long_context=True,
        parameters=parameters,
    )

    predictions_torch = ttnn.to_torch(predictions)

    print(f"\nLong Context Test:")
    print(f"  Input length: {long_context_length}")
    print(f"  Output shape: {predictions_torch.shape}")

    assert predictions_torch.shape[1] == config.prediction_length


def test_streaming_inference(device, config):
    model_name = "ibm/patchtst-etth1-forecasting-96"
    reference_model = create_reference_model(model_name=model_name, device="cpu")
    config = reference_model.config

    parameters = ttnn.load_model_parameters_from_torch(
        reference_model.model, device=device, dtype=ttnn.bfloat16
    )

    pipeline = StreamingPipeline(config, device, parameters)

    print(f"\nStreaming Inference Test:")
    print(f"  Context length: {config.context_length}")

    for t in range(config.context_length + 10):
        timestep_data = torch.randn(config.num_input_channels)

        predictions = pipeline.process_timestep(timestep_data)

        if predictions is not None:
            print(f"  Timestep {t}: Generated predictions with shape {predictions.shape}")
            assert predictions.shape[1] == config.prediction_length

    pipeline.reset()


def test_stage3_vs_baseline_performance(device, config):
    model_name = "ibm/patchtst-etth1-forecasting-96"
    reference_model = create_reference_model(model_name=model_name, device="cpu")
    config = reference_model.config

    batch_size = 32
    past_values = torch.randn(batch_size, config.context_length, config.num_input_channels)
    past_values_ttnn = preprocess_inputs(past_values, device)

    parameters = ttnn.load_model_parameters_from_torch(
        reference_model.model, device=device, dtype=ttnn.bfloat16
    )

    from models.demos.patchtst.tt.patchtst import patchtst_for_prediction

    import time

    num_iterations = 20

    baseline_times = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        _ = patchtst_for_prediction(
            config, past_values_ttnn, device=device, channel_independent=True, parameters=parameters
        )
        baseline_times.append(time.perf_counter() - start)

    stage3_times = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        _ = patchtst_for_prediction_stage3(
            config,
            past_values_ttnn,
            device=device,
            use_flash_attention=True,
            use_multicore=True,
            parameters=parameters,
        )
        stage3_times.append(time.perf_counter() - start)

    baseline_avg = sum(baseline_times) / len(baseline_times)
    stage3_avg = sum(stage3_times) / len(stage3_times)
    speedup = baseline_avg / stage3_avg

    print(f"\nStage 3 vs Baseline Performance:")
    print(f"  Baseline avg: {baseline_avg*1000:.2f} ms")
    print(f"  Stage 3 avg: {stage3_avg*1000:.2f} ms")
    print(f"  Speedup: {speedup:.2f}x")

    assert speedup > 1.0, f"Stage 3 should be faster than baseline"


if __name__ == "__main__":
    pytest.main([__file__])
