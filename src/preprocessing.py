"""Lazy conversion of wafer maps to two-channel model inputs."""

import numpy as np
import torch
import torch.nn.functional as functional


def preprocess_wafer(wafer_map, target_size=64):
    """Create valid/defect channels, resize with nearest-neighbor, and pad."""
    if target_size <= 0:
        raise ValueError("target_size must be positive")
    wafer = torch.as_tensor(np.asarray(wafer_map))
    if wafer.ndim != 2:
        raise ValueError("wafer_map must be a two-dimensional array")
    channels = torch.stack([(wafer > 0).float(), (wafer == 2).float()])
    height, width = channels.shape[-2:]
    scale = min(target_size / height, target_size / width)
    resized_height = max(1, round(height * scale))
    resized_width = max(1, round(width * scale))
    resized = functional.interpolate(
        channels.unsqueeze(0),
        size=(resized_height, resized_width),
        mode="nearest",
    ).squeeze(0)
    output = torch.zeros((2, target_size, target_size), dtype=torch.float32)
    top = (target_size - resized_height) // 2
    left = (target_size - resized_width) // 2
    output[:, top:top + resized_height, left:left + resized_width] = resized
    return output
