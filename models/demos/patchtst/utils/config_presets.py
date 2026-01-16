# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

from transformers import PatchTSTConfig


def get_etth1_config(prediction_length=96):
    return PatchTSTConfig(
        num_input_channels=7,
        context_length=512,
        patch_length=16,
        patch_stride=8,
        d_model=128,
        num_attention_heads=16,
        num_hidden_layers=3,
        ffn_dim=256,
        dropout=0.2,
        attention_dropout=0.2,
        head_dropout=0.0,
        pooling_type="mean",
        channel_attention=False,
        prediction_length=prediction_length,
        num_targets=7,
        norm_type="batchnorm",
        scaling="std",
        positional_encoding_type="sincos",
    )


def get_weather_config(prediction_length=96):
    return PatchTSTConfig(
        num_input_channels=21,
        context_length=512,
        patch_length=16,
        patch_stride=8,
        d_model=128,
        num_attention_heads=16,
        num_hidden_layers=3,
        ffn_dim=256,
        dropout=0.2,
        attention_dropout=0.2,
        head_dropout=0.0,
        pooling_type="mean",
        channel_attention=False,
        prediction_length=prediction_length,
        num_targets=21,
        norm_type="batchnorm",
        scaling="std",
        positional_encoding_type="sincos",
    )


def get_traffic_config(prediction_length=96):
    return PatchTSTConfig(
        num_input_channels=862,
        context_length=512,
        patch_length=16,
        patch_stride=8,
        d_model=128,
        num_attention_heads=16,
        num_hidden_layers=3,
        ffn_dim=256,
        dropout=0.2,
        attention_dropout=0.2,
        head_dropout=0.0,
        pooling_type="mean",
        channel_attention=False,
        prediction_length=prediction_length,
        num_targets=862,
        norm_type="batchnorm",
        scaling="std",
        positional_encoding_type="sincos",
    )


def get_small_config():
    return PatchTSTConfig(
        num_input_channels=7,
        context_length=256,
        patch_length=8,
        patch_stride=4,
        d_model=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        ffn_dim=128,
        dropout=0.1,
        attention_dropout=0.1,
        head_dropout=0.0,
        pooling_type="mean",
        channel_attention=False,
        prediction_length=96,
        num_targets=7,
        norm_type="batchnorm",
        scaling="std",
        positional_encoding_type="sincos",
    )


def get_large_config():
    return PatchTSTConfig(
        num_input_channels=7,
        context_length=1024,
        patch_length=32,
        patch_stride=16,
        d_model=256,
        num_attention_heads=16,
        num_hidden_layers=6,
        ffn_dim=512,
        dropout=0.3,
        attention_dropout=0.3,
        head_dropout=0.0,
        pooling_type="mean",
        channel_attention=True,
        prediction_length=96,
        num_targets=7,
        norm_type="batchnorm",
        scaling="std",
        positional_encoding_type="sincos",
    )


PRESET_CONFIGS = {
    "etth1": get_etth1_config,
    "weather": get_weather_config,
    "traffic": get_traffic_config,
    "small": get_small_config,
    "large": get_large_config,
}


def get_config_by_name(name, prediction_length=96):
    if name not in PRESET_CONFIGS:
        raise ValueError(f"Unknown config preset: {name}. Available: {list(PRESET_CONFIGS.keys())}")

    config_fn = PRESET_CONFIGS[name]

    if name in ["etth1", "weather", "traffic"]:
        return config_fn(prediction_length=prediction_length)
    else:
        return config_fn()
