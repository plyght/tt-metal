# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn

from models.demos.patchtst.tt.patching import patchify_channel_independent
from models.demos.patchtst.tt.optimized.embedding_optimized import (
    patch_value_embedding_channel_independent_optimized,
    add_positional_encoding_optimized,
)
from models.demos.patchtst.tt.optimized.flash_attention import flash_attention_optimized
from models.demos.patchtst.tt.optimized.multicore import MultiCoreConfig, parallel_head_processing
from models.demos.patchtst.tt.optimized.long_context import long_context_patching, sparse_attention_mask
from models.demos.patchtst.tt.optimized.heads_optimized import forecasting_head_optimized
from models.demos.patchtst.tt.optimized.memory_config import create_memory_config


def transformer_encoder_layer_stage3(
    config,
    hidden_states,
    attention_mask=None,
    device=None,
    memory_config=None,
    use_flash_attention=True,
    multicore_config=None,
    *,
    parameters,
):
    norm_eps = 1e-5

    if memory_config is None:
        memory_config = ttnn.L1_MEMORY_CONFIG

    residual = hidden_states

    hidden_states = ttnn.layer_norm(
        hidden_states,
        weight=parameters.self_attn_layer_norm.weight,
        bias=parameters.self_attn_layer_norm.bias,
        epsilon=norm_eps,
        memory_config=memory_config,
    )

    if use_flash_attention:
        attention_output = flash_attention_optimized(
            config,
            hidden_states,
            attention_mask,
            device=device,
            memory_config=memory_config,
            parameters=parameters,
        )
    elif multicore_config:
        attention_output = parallel_head_processing(
            config,
            hidden_states,
            device=device,
            multicore_config=multicore_config,
            parameters=parameters,
        )
    else:
        from models.demos.patchtst.tt.optimized.transformer_encoder_optimized import (
            transformer_encoder_attention_optimized,
        )

        attention_output = transformer_encoder_attention_optimized(
            config,
            hidden_states,
            attention_mask,
            device=device,
            memory_config=memory_config,
            parameters=parameters,
        )

    hidden_states = ttnn.add(residual, attention_output, memory_config=memory_config)

    residual = hidden_states

    hidden_states = ttnn.layer_norm(
        hidden_states,
        weight=parameters.final_layer_norm.weight,
        bias=parameters.final_layer_norm.bias,
        epsilon=norm_eps,
        memory_config=memory_config,
    )

    from models.demos.patchtst.tt.optimized.transformer_encoder_optimized import fused_ffn

    feedforward_output = fused_ffn(
        config,
        hidden_states,
        device=device,
        memory_config=memory_config,
        parameters=parameters,
    )

    output = ttnn.add(residual, feedforward_output, memory_config=memory_config)

    return output


def transformer_encoder_stage3(
    config,
    hidden_states,
    attention_mask=None,
    device=None,
    memory_config=None,
    use_flash_attention=True,
    multicore_config=None,
    *,
    parameters,
):
    encoder_output = hidden_states

    for layer_idx, layer_parameters in enumerate(parameters.layers):
        encoder_output = transformer_encoder_layer_stage3(
            config,
            encoder_output,
            attention_mask,
            device=device,
            memory_config=memory_config,
            use_flash_attention=use_flash_attention,
            multicore_config=multicore_config,
            parameters=layer_parameters,
        )

    return encoder_output


def patchtst_for_prediction_stage3(
    config,
    past_values,
    device=None,
    channel_independent=True,
    use_flash_attention=True,
    use_multicore=True,
    use_long_context=False,
    memory_config_manager=None,
    *,
    parameters,
):
    if memory_config_manager is None and device is not None:
        memory_config_manager = create_memory_config(device)

    multicore_config = MultiCoreConfig(device) if use_multicore and device else None

    if use_long_context and past_values.shape[1] > 512:
        patches = long_context_patching(
            config,
            past_values,
            max_patches=512,
            device=device,
        )

        batch_size, num_patches, _ = patches.shape
        attention_mask = sparse_attention_mask(
            num_patches,
            window_size=256,
            device=device,
        )
    else:
        if channel_independent:
            patches = patchify_channel_independent(config, past_values, device=device)
        else:
            from models.demos.patchtst.tt.patching import patchify

            patches = patchify(config, past_values, device=device)

        attention_mask = None

    embeddings = patch_value_embedding_channel_independent_optimized(
        config,
        patches,
        device=device,
        memory_config=memory_config_manager.get_interleaved_config()
        if memory_config_manager
        else None,
        parameters=parameters.model,
    )

    embeddings = add_positional_encoding_optimized(
        config,
        embeddings,
        device=device,
        memory_config=memory_config_manager.get_interleaved_config()
        if memory_config_manager
        else None,
        parameters=parameters.model,
    )

    encoder_output = transformer_encoder_stage3(
        config,
        embeddings,
        attention_mask=attention_mask,
        device=device,
        memory_config=memory_config_manager.get_interleaved_config()
        if memory_config_manager
        else None,
        use_flash_attention=use_flash_attention,
        multicore_config=multicore_config,
        parameters=parameters.model.encoder,
    )

    predictions = forecasting_head_optimized(
        config,
        encoder_output,
        device=device,
        memory_config=memory_config_manager.get_head_config(past_values.shape[0], config.prediction_length)
        if memory_config_manager
        else None,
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
