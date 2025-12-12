# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
from transformers import PatchTSTConfig, PatchTSTForPrediction, PatchTSTModel


class PatchTSTReference:
    def __init__(self, model_name="ibm/patchtst-etth1-forecasting-96", device="cpu"):
        self.device = device
        self.model = PatchTSTForPrediction.from_pretrained(model_name).to(device)
        self.config = self.model.config
        self.model.eval()

    def forward(self, past_values, past_time_features=None, future_time_features=None):
        with torch.no_grad():
            outputs = self.model(
                past_values=past_values,
                past_time_features=past_time_features,
                future_time_features=future_time_features,
            )
        return outputs

    def get_config_dict(self):
        return {
            "num_input_channels": self.config.num_input_channels,
            "context_length": self.config.context_length,
            "patch_length": self.config.patch_length,
            "patch_stride": self.config.patch_stride,
            "d_model": self.config.d_model,
            "num_attention_heads": self.config.num_attention_heads,
            "num_hidden_layers": self.config.num_hidden_layers,
            "ffn_dim": self.config.ffn_dim,
            "dropout": self.config.dropout,
            "attention_dropout": self.config.attention_dropout,
            "head_dropout": self.config.head_dropout,
            "pooling_type": self.config.pooling_type,
            "channel_attention": self.config.channel_attention,
            "prediction_length": self.config.prediction_length,
            "num_targets": self.config.num_targets,
            "num_parallel_samples": self.config.num_parallel_samples,
            "norm_type": self.config.norm_type,
            "scaling": self.config.scaling,
            "positional_encoding_type": self.config.positional_encoding_type,
        }


def create_reference_model(model_name="ibm/patchtst-etth1-forecasting-96", device="cpu"):
    return PatchTSTReference(model_name=model_name, device=device)


def get_model_summary(model):
    total_params = sum(p.numel() for p in model.model.parameters())
    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)

    summary = {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "config": model.get_config_dict(),
    }

    return summary
