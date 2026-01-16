# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn
from transformers import PatchTSTConfig, PatchTSTForPrediction

from models.demos.patchtst.tt.patchtst import patchtst_for_prediction, preprocess_inputs
from models.demos.patchtst.reference.patchtst_reference import create_reference_model, get_model_summary


def run_demo(device, model_name="ibm/patchtst-etth1-forecasting-96", batch_size=1):
    print(f"Loading reference model: {model_name}")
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

    print(f"\nRunning TTNN model...")
    past_values_ttnn = preprocess_inputs(past_values, device)

    parameters = ttnn.load_model_parameters_from_torch(
        reference_model.model, device=device, dtype=ttnn.bfloat16
    )

    ttnn_predictions = patchtst_for_prediction(
        config,
        past_values_ttnn,
        device=device,
        channel_independent=True,
        parameters=parameters,
    )

    ttnn_predictions_torch = ttnn.to_torch(ttnn_predictions)

    print(f"TTNN output shape: {ttnn_predictions_torch.shape}")

    mse = torch.mean((reference_predictions - ttnn_predictions_torch) ** 2).item()
    mae = torch.mean(torch.abs(reference_predictions - ttnn_predictions_torch)).item()
    correlation = torch.corrcoef(
        torch.stack([reference_predictions.flatten(), ttnn_predictions_torch.flatten()])
    )[0, 1].item()

    print(f"\nAccuracy Metrics:")
    print(f"  MSE: {mse:.6f}")
    print(f"  MAE: {mae:.6f}")
    print(f"  Correlation: {correlation:.6f}")

    return {
        "reference_predictions": reference_predictions,
        "ttnn_predictions": ttnn_predictions_torch,
        "mse": mse,
        "mae": mae,
        "correlation": correlation,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PatchTST Demo")
    parser.add_argument("--model_name", type=str, default="ibm/patchtst-etth1-forecasting-96")
    parser.add_argument("--batch_size", type=int, default=1)
    args = parser.parse_args()

    device = ttnn.open_device(device_id=0)

    try:
        results = run_demo(device, model_name=args.model_name, batch_size=args.batch_size)
        print("\nDemo completed successfully!")
    finally:
        ttnn.close_device(device)
