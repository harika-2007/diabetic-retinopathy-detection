import numpy as np
import pytest
import torch

from src.models.deep_models import GradCAM, build_model, overlay_heatmap
from src.training.train_deep import GPUAugment


@pytest.mark.parametrize("arch", ["custom_cnn", "mobilenet_v2", "efficientnet_b0"])
def test_forward_shape(arch):
    model = build_model(arch, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 128, 128)).shape == (2, 5)


def test_unknown_arch():
    with pytest.raises(ValueError):
        build_model("resnet9000")


def test_gradcam_and_overlay():
    model = build_model("custom_cnn", pretrained=False)
    cam, probs = GradCAM(model)(torch.randn(1, 3, 128, 128))
    assert cam.shape == (128, 128) and 0 <= cam.min() and cam.max() <= 1
    assert np.isclose(probs.sum(), 1, atol=1e-4)
    out = overlay_heatmap(np.zeros((64, 64, 3), np.uint8), cam)
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8


def test_gpu_augment_shapes_and_eval_is_deterministic():
    x = torch.randint(0, 255, (4, 3, 64, 64), dtype=torch.uint8)
    assert GPUAugment(train=True)(x).shape == (4, 3, 64, 64)
    ev = GPUAugment(train=False)
    assert torch.equal(ev(x), ev(x))
