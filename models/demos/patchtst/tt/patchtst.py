# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

from typing import Optional, Tuple

import torch
import ttnn

from models.demos.patchtst.tt.patching import patchify, patchify_channel_independent
from models.demos.patchtst.tt.embedding import (
    patch_value_embedding,
    patch_value_embedding_channel_independent,
    add_positional_encoding,
    add_cls_token,
)
from models.demos.patchtst.tt.positional_encoding import (
    create_sinusoidal_positional_encoding,
    create_learnable_positional_encoding,
    create_positional_encoding,
)
from models.demos.patchtst.tt.transformer_encoder import transformer_encoder
from models.demos.patchtst.tt.channel_attention import channel_attention
from models.demos.patchtst.tt.heads import (
    forecasting_head,
    classification_head,
    regression_head,
    pretraining_head,
)
from models.demos.patchtst.tt.masking import random_masking, forecast_masking


def patchtst_model(
    config: object,
    past_values: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
    channel_independent: bool = True,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    Core PatchTST encoder model that transforms time series into learned representations.

    Args:
        config: PatchTSTConfig with model architecture settings.
        past_values: Input time series tensor of shape (batch, seq_len, channels).
        device: Optional TTNN device for hardware acceleration.
        channel_independent: If True, process each channel separately with shared weights.
        parameters: Model parameters including embeddings and encoder weights.

    Returns:
        Encoder output tensor of shape (batch, num_patches, d_model) for channel-mixed mode,
        or (batch*channels, num_patches, d_model) for channel-independent mode.
    """
    if channel_independent:
        patches = patchify_channel_independent(config, past_values, device=device)
        embeddings = patch_value_embedding_channel_independent(config, patches, device=device, parameters=parameters)
    else:
        patches = patchify(config, past_values, device=device)
        embeddings = patch_value_embedding(config, patches, device=device, parameters=parameters)

    embeddings = add_positional_encoding(config, embeddings, device=device, parameters=parameters)

    encoder_output = transformer_encoder(
        config, embeddings, attention_mask=None, device=device, parameters=parameters.encoder
    )

    return encoder_output


def patchtst_for_prediction(
    config: object,
    past_values: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
    channel_independent: bool = True,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    PatchTST model for time series forecasting tasks.

    Args:
        config: PatchTSTConfig with forecast horizon in prediction_length.
        past_values: Input time series tensor of shape (batch, seq_len, channels).
        device: Optional TTNN device for hardware acceleration.
        channel_independent: If True, process each channel separately with shared weights.
        parameters: Model parameters including encoder and forecasting head weights.

    Returns:
        Forecast predictions tensor of shape (batch, prediction_length, channels).
    """
    encoder_output = patchtst_model(
        config,
        past_values,
        device=device,
        channel_independent=channel_independent,
        parameters=parameters.model,
    )

    predictions = forecasting_head(config, encoder_output, device=device, parameters=parameters.head)

    if channel_independent:
        batch_size = past_values.shape[0]
        num_channels = config.num_input_channels
        prediction_length = config.prediction_length

        predictions = ttnn.to_layout(predictions, ttnn.ROW_MAJOR_LAYOUT)
        predictions = ttnn.reshape(predictions, (batch_size, num_channels, prediction_length))
        predictions = ttnn.permute(predictions, (0, 2, 1))
        predictions = ttnn.to_layout(predictions, ttnn.TILE_LAYOUT)

    return predictions


def patchtst_for_classification(
    config: object,
    past_values: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
    channel_independent: bool = False,
    use_cls_token: bool = True,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    PatchTST model for time series classification tasks.

    Args:
        config: PatchTSTConfig with num_targets specifying number of classes.
        past_values: Input time series tensor of shape (batch, seq_len, channels).
        device: Optional TTNN device for hardware acceleration.
        channel_independent: If True, process each channel separately with shared weights.
        use_cls_token: If True, prepend CLS token and use for classification.
        parameters: Model parameters including encoder and classification head weights.

    Returns:
        Classification logits tensor of shape (batch, num_targets).
    """
    if channel_independent:
        patches = patchify_channel_independent(config, past_values, device=device)
        embeddings = patch_value_embedding_channel_independent(
            config, patches, device=device, parameters=parameters.model
        )
    else:
        patches = patchify(config, past_values, device=device)
        embeddings = patch_value_embedding(config, patches, device=device, parameters=parameters.model)

    if use_cls_token and hasattr(parameters.model, "cls_token"):
        embeddings = add_cls_token(config, embeddings, device=device, parameters=parameters.model)

    embeddings = add_positional_encoding(config, embeddings, device=device, parameters=parameters.model)

    encoder_output = transformer_encoder(
        config, embeddings, attention_mask=None, device=device, parameters=parameters.model.encoder
    )

    if use_cls_token:
        cls_output = ttnn.slice(encoder_output, [0, 0, 0], [encoder_output.shape[0], 1, encoder_output.shape[2]])
        cls_output = ttnn.squeeze(cls_output, 1)
        logits = ttnn.linear(
            cls_output,
            parameters.head.weight,
            bias=parameters.head.bias,
            core_grid=device.core_grid if device else None,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
        )
    else:
        logits = classification_head(config, encoder_output, device=device, parameters=parameters.head)

    return logits


def patchtst_for_regression(
    config: object,
    past_values: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
    channel_independent: bool = False,
    *,
    parameters: object,
) -> ttnn.Tensor:
    """
    PatchTST model for time series regression tasks.

    Args:
        config: PatchTSTConfig with num_targets specifying output dimension.
        past_values: Input time series tensor of shape (batch, seq_len, channels).
        device: Optional TTNN device for hardware acceleration.
        channel_independent: If True, process each channel separately with shared weights.
        parameters: Model parameters including encoder and regression head weights.

    Returns:
        Regression output tensor of shape (batch, num_targets).
    """
    encoder_output = patchtst_model(
        config,
        past_values,
        device=device,
        channel_independent=channel_independent,
        parameters=parameters.model,
    )

    output = regression_head(config, encoder_output, device=device, parameters=parameters.head)

    return output


def patchtst_for_pretraining(
    config: object,
    past_values: ttnn.Tensor,
    device: Optional[ttnn.Device] = None,
    channel_independent: bool = True,
    mask_type: str = "random",
    mask_ratio: float = 0.4,
    num_forecast_patches: int = 1,
    *,
    parameters: object,
) -> Tuple[ttnn.Tensor, ttnn.Tensor]:
    """
    PatchTST model for self-supervised pre-training with masked reconstruction.

    Args:
        config: PatchTSTConfig with model architecture settings.
        past_values: Input time series tensor of shape (batch, seq_len, channels).
        device: Optional TTNN device for hardware acceleration.
        channel_independent: If True, process each channel separately with shared weights.
        mask_type: Masking strategy - "random" for BERT-style or "forecast" for future prediction.
        mask_ratio: Fraction of patches to mask (0.0 to 1.0) when mask_type="random".
        num_forecast_patches: Number of future patches to predict when mask_type="forecast".
        parameters: Model parameters including encoder and pretraining head weights.

    Returns:
        Tuple of (reconstructed_patches, mask) where reconstructed has shape
        (batch, num_patches, patch_length) and mask indicates masked positions.
    """
    if channel_independent:
        patches = patchify_channel_independent(config, past_values, device=device)
        embeddings = patch_value_embedding_channel_independent(
            config, patches, device=device, parameters=parameters.model
        )
    else:
        patches = patchify(config, past_values, device=device)
        embeddings = patch_value_embedding(config, patches, device=device, parameters=parameters.model)

    if mask_type == "random":
        embeddings, mask = random_masking(config, embeddings, mask_ratio=mask_ratio, device=device)
    elif mask_type == "forecast":
        embeddings, mask = forecast_masking(
            config, embeddings, num_forecast_patches=num_forecast_patches, device=device
        )

    embeddings = add_positional_encoding(config, embeddings, device=device, parameters=parameters.model)

    encoder_output = transformer_encoder(
        config, embeddings, attention_mask=None, device=device, parameters=parameters.model.encoder
    )

    reconstructed = pretraining_head(config, encoder_output, device=device, parameters=parameters.head)

    return reconstructed, mask


def preprocess_inputs(
    past_values: torch.Tensor,
    device: ttnn.Device,
) -> ttnn.Tensor:
    """
    Convert PyTorch time series tensors to TTNN format for hardware acceleration.

    Args:
        past_values: PyTorch tensor of shape (batch, seq_len, channels).
        device: TTNN device for tensor placement.

    Returns:
        TTNN tensor with bfloat16 precision and tile layout.
    """
    batch_size, sequence_length, num_channels = past_values.shape

    past_values_ttnn = ttnn.from_torch(
        past_values,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    return past_values_ttnn
