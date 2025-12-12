# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn
from transformers import PatchTSTConfig, PatchTSTForPrediction

from models.demos.patchtst.tt.patchtst import patchtst_for_prediction, preprocess_inputs
from models.demos.patchtst.tt.patching import patchify
from models.demos.patchtst.tt.embedding import patch_value_embedding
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


@pytest.fixture
def sample_input(config):
    batch_size = 2
    return torch.randn(batch_size, config.context_length, config.num_input_channels)


def test_patching_layer(device, config, sample_input):
    past_values_ttnn = preprocess_inputs(sample_input, device)

    patches = patchify(config, past_values_ttnn, device=device)
    patches_torch = ttnn.to_torch(patches)

    expected_num_patches = (config.context_length - config.patch_length) // config.patch_stride + 1
    expected_patch_dim = config.patch_length * config.num_input_channels

    assert patches_torch.shape[0] == sample_input.shape[0]
    assert patches_torch.shape[1] == expected_num_patches
    assert patches_torch.shape[2] == expected_patch_dim


def test_patch_embedding(device, config, sample_input):
    past_values_ttnn = preprocess_inputs(sample_input, device)

    patches = patchify(config, past_values_ttnn, device=device)

    patch_dim = config.patch_length * config.num_input_channels
    embedding_weight = torch.randn(config.d_model, patch_dim)
    embedding_bias = torch.randn(config.d_model)

    class Parameters:
        class ValueEmbedding:
            weight = ttnn.from_torch(embedding_weight, dtype=ttnn.bfloat16, device=device)
            bias = ttnn.from_torch(embedding_bias, dtype=ttnn.bfloat16, device=device)

        value_embedding = ValueEmbedding()

    parameters = Parameters()

    embeddings = patch_value_embedding(config, patches, device=device, parameters=parameters)
    embeddings_torch = ttnn.to_torch(embeddings)

    assert embeddings_torch.shape[0] == sample_input.shape[0]
    assert embeddings_torch.shape[2] == config.d_model


def test_end_to_end_model(device, sample_input):
    model_name = "ibm/patchtst-etth1-forecasting-96"
    reference_model = create_reference_model(model_name=model_name, device="cpu")
    config = reference_model.config

    with torch.no_grad():
        reference_output = reference_model.forward(past_values=sample_input)
        reference_predictions = reference_output.prediction_outputs

    past_values_ttnn = preprocess_inputs(sample_input, device)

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

    assert ttnn_predictions_torch.shape == reference_predictions.shape

    mse = torch.mean((reference_predictions - ttnn_predictions_torch) ** 2).item()
    correlation = torch.corrcoef(
        torch.stack([reference_predictions.flatten(), ttnn_predictions_torch.flatten()])
    )[0, 1].item()

    assert mse < 0.01, f"MSE too high: {mse}"
    assert correlation > 0.90, f"Correlation too low: {correlation}"


if __name__ == "__main__":
    pytest.main([__file__])
