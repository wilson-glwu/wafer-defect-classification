import numpy as np
import torch
from torch import nn

from src.gradcam import gradcam, scratch_geometry


def make_model():
    conv = nn.Conv2d(2, 1, 1, stride=2, bias=False)
    with torch.no_grad():
        conv.weight.fill_(1)
    return nn.Sequential(conv, nn.AdaptiveAvgPool2d(1), nn.Flatten())


def test_gradcam_logit_gradient_and_resize():
    model = make_model()
    image = torch.arange(32, dtype=torch.float32).reshape(2, 4, 4)
    with torch.no_grad():
        result = gradcam(model, model[0], image, target_class=0)
    expected = torch.tensor([[0.0, 0.2], [0.8, 1.0]])
    torch.testing.assert_close(result["native"], expected)
    assert result["heatmap"].shape == (4, 4)
    assert model[0].weight.grad is None
    assert not model.training and not model[0]._forward_hooks


def test_zero_map_and_hook_cleanup_on_error():
    model = make_model()
    image = torch.zeros(2, 4, 4)
    for _ in range(2):
        assert torch.count_nonzero(gradcam(model, model[0], image)["heatmap"]) == 0
    image.fill_(float("nan"))
    try:
        gradcam(model, model[0], image)
    except ValueError as error:
        assert "Non-finite" in str(error)
    else:
        raise AssertionError("Expected non-finite logits to be rejected")
    assert not model[0]._forward_hooks


def test_geometry_line_and_insufficient_defects():
    wafer = np.ones((8, 12))
    wafer[3, 2:8] = 2
    result, residuals = scratch_geometry(wafer)
    assert result["defect_count"] == 6
    assert result["defect_ratio"] == 6 / 96
    assert np.isclose(result["pca1_ratio"], 1)
    assert np.isclose(result["axial_extent"], 5 / np.hypot(8, 12))
    np.testing.assert_allclose(residuals, 0, atol=1e-12)
    result, residuals = scratch_geometry(np.zeros((4, 4)))
    assert np.isnan(result["defect_ratio"]) and np.isnan(result["pca1_ratio"])
    assert not residuals.size
