"""Grad-CAM and size-normalized wafer geometry for validation diagnostics."""

import numpy as np
import torch
from torch.nn import functional as F


@torch.enable_grad()
def gradcam(model, target_layer, image, target_class=None):
    """Return a normalized native CAM, resized CAM and prediction from one CHW image."""
    if image.ndim != 3:
        raise ValueError("Expected one CHW wafer image")
    model.eval()
    activations = []
    handle = target_layer.register_forward_hook(
        lambda _module, _inputs, output: activations.append(output)
    )
    try:
        logits = model(image.detach().unsqueeze(0).requires_grad_(True))
        if len(activations) != 1:
            raise ValueError("Target layer must run exactly once")
        feature_map = activations[0]
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite model logits: no reliable prediction")
        probabilities = logits.detach().softmax(dim=1)
        predicted = int(probabilities.argmax(dim=1).item())
        target = predicted if target_class is None else target_class
        if not 0 <= target < logits.shape[1]:
            raise ValueError("Target class is outside the model output range")
        gradients, = torch.autograd.grad(logits[0, target], feature_map)
        weights = gradients.float().mean(dim=(-2, -1), keepdim=True)
        cam = (weights * feature_map.detach().float()).sum(dim=1).relu()
        cam = torch.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)
        cam = cam - cam.amin()
        maximum = cam.amax()
        if maximum.item() > 0:
            cam = cam / maximum
        resized = F.interpolate(
            cam.unsqueeze(1), size=image.shape[-2:], mode="bilinear",
            align_corners=False,
        )
        return {
            "native": cam[0].cpu(), "heatmap": resized[0, 0].cpu(),
            "target": target, "predicted": predicted,
            "probability": probabilities[0, predicted].item(),
        }
    finally:
        handle.remove()


def scratch_geometry(wafer_map):
    """Measure defect geometry in units of the original map diagonal."""
    wafer = np.asarray(wafer_map)
    points = np.argwhere(wafer == 2)
    count = len(points)
    valid = np.count_nonzero((wafer == 1) | (wafer == 2))
    result = {
        "defect_count": count, "defect_ratio": count / valid if valid else np.nan,
        "pca1_ratio": np.nan, "axial_extent": np.nan, "residual_rms": np.nan,
        "residual_p50": np.nan, "residual_p90": np.nan,
    }
    if count < 2:
        return result, np.array([])

    centered = (points - points.mean(axis=0)) / np.hypot(*wafer.shape)
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    variance = singular ** 2
    if variance.sum() == 0:
        return result, np.array([])
    along, across = (centered @ axes.T).T
    residuals = np.abs(across)
    result.update(
        pca1_ratio=variance[0] / variance.sum(),
        axial_extent=np.ptp(along),
        residual_rms=np.sqrt(np.mean(across ** 2)),
        residual_p50=np.quantile(residuals, 0.5),
        residual_p90=np.quantile(residuals, 0.9),
    )
    return result, residuals
