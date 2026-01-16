# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import numpy as np


def calculate_pcc(reference, output):
    reference_flat = reference.flatten()
    output_flat = output.flatten()

    correlation_matrix = np.corrcoef(reference_flat, output_flat)
    pcc = correlation_matrix[0, 1]

    return pcc


def calculate_metrics(reference, output):
    mse = torch.mean((reference - output) ** 2).item()
    mae = torch.mean(torch.abs(reference - output)).item()
    rmse = torch.sqrt(torch.tensor(mse)).item()
    pcc = calculate_pcc(reference.numpy(), output.numpy())

    return {
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "pcc": pcc,
    }


def print_metrics(metrics, title="Metrics"):
    print(f"\n{title}:")
    print(f"  MSE:  {metrics['mse']:.6f}")
    print(f"  MAE:  {metrics['mae']:.6f}")
    print(f"  RMSE: {metrics['rmse']:.6f}")
    print(f"  PCC:  {metrics['pcc']:.6f}")


def validate_config(config):
    assert config.context_length > 0, "context_length must be positive"
    assert config.patch_length > 0, "patch_length must be positive"
    assert config.patch_stride > 0, "patch_stride must be positive"
    assert config.d_model > 0, "d_model must be positive"
    assert config.num_attention_heads > 0, "num_attention_heads must be positive"
    assert config.num_hidden_layers > 0, "num_hidden_layers must be positive"
    assert config.d_model % config.num_attention_heads == 0, "d_model must be divisible by num_attention_heads"

    num_patches = (config.context_length - config.patch_length) // config.patch_stride + 1
    assert num_patches > 0, "Invalid patch configuration - no patches can be extracted"

    print(f"Configuration validated:")
    print(f"  Context length: {config.context_length}")
    print(f"  Patch length: {config.patch_length}")
    print(f"  Patch stride: {config.patch_stride}")
    print(f"  Number of patches: {num_patches}")
    print(f"  Model dimension: {config.d_model}")
    print(f"  Attention heads: {config.num_attention_heads}")
    print(f"  Encoder layers: {config.num_hidden_layers}")


def format_time(seconds):
    if seconds < 1:
        return f"{seconds * 1000:.2f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    else:
        minutes = int(seconds // 60)
        remaining_seconds = seconds % 60
        return f"{minutes}m {remaining_seconds:.2f}s"
