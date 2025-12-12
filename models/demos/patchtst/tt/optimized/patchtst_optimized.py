# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn

from models.demos.patchtst.tt.patching import patchify, patchify_channel_independent
from models.demos.patchtst.tt.optimized.embedding_optimized import (
    fused_patch_embed_and_position,
    patch_value_embedding_channel_independent_optimized,
    add_positional_encoding_optimized,
)
from models.demos.patchtst.tt.optimized.transformer_encoder_optimized import transformer_encoder_optimized
from models.demos.patchtst.tt.optimized.heads_optimized import (
    forecasting_head_optimized,
    classification_head_optimized,
    regression_head_optimized,
)
from models.demos.patchtst.tt.optimized.memory_config import create_memory_config


def patchtst_model_optimized(
    config,
    past_values,
    device=None,
    channel_independent=True,
    memory_config_manager=None,
    *,
    parameters,
):
    if memory_config_manager is None and device is not None:
        memory_config_manager = create_memory_config(device)

    if channel_independent:
        patches = patchify_channel_independent(config, past_values, device=device)
        embeddings = patch_value_embedding_channel_independent_optimized(
            config,
            patches,
            device=device,
            memory_config=memory_config_manager.get_interleaved_config() if memory_config_manager else None,
            parameters=parameters,
        )
        embeddings = add_positional_encoding_optimized(
            config,
            embeddings,
            device=device,
            memory_config=memory_config_manager.get_interleaved_config() if memory_config_manager else None,
            parameters=parameters,
        )
    else:
        patches = patchify(config, past_values, device=device)
        embeddings = fused_patch_embed_and_position(
            config,
            patches,
            device=device,
            memory_config=memory_config_manager.get_interleaved_config() if memory_config_manager else None,
            parameters=parameters,
        )

    encoder_output = transformer_encoder_optimized(
        config,
        embeddings,
        attention_mask=None,
        device=device,
        memory_config=memory_config_manager.get_interleaved_config() if memory_config_manager else None,
        parameters=parameters.encoder,
    )

    return encoder_output


def patchtst_for_prediction_optimized(
    config,
    past_values,
    device=None,
    channel_independent=True,
    memory_config_manager=None,
    *,
    parameters,
):
    if memory_config_manager is None and device is not None:
        memory_config_manager = create_memory_config(device)

    encoder_output = patchtst_model_optimized(
        config,
        past_values,
        device=device,
        channel_independent=channel_independent,
        memory_config_manager=memory_config_manager,
        parameters=parameters.model,
    )

    predictions = forecasting_head_optimized(
        config,
        encoder_output,
        device=device,
        memory_config=memory_config_manager.get_head_config(
            past_values.shape[0], config.prediction_length
        ) if memory_config_manager else None,
        parameters=parameters.head,
    )

    if channel_independent:
        batch_size = past_values.shape[0]
        num_channels = config.num_input_channels
        prediction_length = config.prediction_length

        predictions = ttnn.to_layout(predictions, ttnn.ROW_MAJOR_LAYOUT)
        predictions = ttnn.reshape(predictions, (batch_size, num_channels, prediction_length))
        predictions = ttnn.permute(predictions, (0, 2, 1))
        predictions = ttnn.to_layout(predictions, ttnn.TILE_LAYOUT)

    return predictions


def patchtst_for_classification_optimized(
    config,
    past_values,
    device=None,
    channel_independent=False,
    memory_config_manager=None,
    *,
    parameters,
):
    if memory_config_manager is None and device is not None:
        memory_config_manager = create_memory_config(device)

    encoder_output = patchtst_model_optimized(
        config,
        past_values,
        device=device,
        channel_independent=channel_independent,
        memory_config_manager=memory_config_manager,
        parameters=parameters.model,
    )

    num_classes = getattr(config, "num_classes", 10)
    logits = classification_head_optimized(
        config,
        encoder_output,
        device=device,
        memory_config=memory_config_manager.get_head_config(
            past_values.shape[0], num_classes
        ) if memory_config_manager else None,
        parameters=parameters.head,
    )

    return logits


def patchtst_for_regression_optimized(
    config,
    past_values,
    device=None,
    channel_independent=False,
    memory_config_manager=None,
    *,
    parameters,
):
    if memory_config_manager is None and device is not None:
        memory_config_manager = create_memory_config(device)

    encoder_output = patchtst_model_optimized(
        config,
        past_values,
        device=device,
        channel_independent=channel_independent,
        memory_config_manager=memory_config_manager,
        parameters=parameters.model,
    )

    output = regression_head_optimized(
        config,
        encoder_output,
        device=device,
        memory_config=memory_config_manager.get_head_config(
            past_values.shape[0], 1
        ) if memory_config_manager else None,
        parameters=parameters.head,
    )

    return output
