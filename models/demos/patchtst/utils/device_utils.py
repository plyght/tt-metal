# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device architecture detection and compute kernel configuration utilities."""

import ttnn
from typing import Optional


def get_compute_kernel_config(device: Optional[ttnn.Device] = None) -> Optional[object]:
    """
    Get the appropriate compute kernel configuration for the target device architecture.

    Args:
        device: TTNN device instance. If None, returns None (CPU mode).

    Returns:
        Compute kernel config appropriate for device architecture, or None if device is None.

    Raises:
        ValueError: If device architecture is not supported.
    """
    if device is None:
        return None

    # Get device architecture
    arch = device.arch()

    # Configure based on architecture
    if arch == ttnn.DeviceArch.WORMHOLE_B0:
        return ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
    elif arch == ttnn.DeviceArch.BLACKHOLE:
        return ttnn.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
    elif arch == ttnn.DeviceArch.GRAYSKULL:
        return ttnn.GrayskullComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
        )
    else:
        raise ValueError(f"Unsupported device architecture: {arch}")


def get_device_name(device: Optional[ttnn.Device]) -> str:
    """
    Get human-readable device name.

    Args:
        device: TTNN device instance.

    Returns:
        Device name string (e.g., "Wormhole", "Blackhole", "Grayskull", "CPU").
    """
    if device is None:
        return "CPU"

    arch = device.arch()

    if arch == ttnn.DeviceArch.WORMHOLE_B0:
        return "Wormhole"
    elif arch == ttnn.DeviceArch.BLACKHOLE:
        return "Blackhole"
    elif arch == ttnn.DeviceArch.GRAYSKULL:
        return "Grayskull"
    else:
        return f"Unknown ({arch})"


def validate_device_compatibility(device: Optional[ttnn.Device], min_cores: int = 1) -> None:
    """
    Validate that device meets minimum requirements for PatchTST.

    Args:
        device: TTNN device instance.
        min_cores: Minimum number of cores required.

    Raises:
        ValueError: If device doesn't meet requirements.
    """
    if device is None:
        return  # CPU mode, no validation needed

    # Check core count
    core_grid = device.core_grid
    num_cores = core_grid.x * core_grid.y

    if num_cores < min_cores:
        raise ValueError(
            f"Device has {num_cores} cores, but {min_cores} required. " f"Core grid: {core_grid.x}x{core_grid.y}"
        )
