"""Deep learning models (PyTorch) and Grad-CAM."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.config import Config

ARCHS = ("custom_cnn", "mobilenet_v2", "efficientnet_b0")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DRClassifier(nn.Module):
    """A convolutional feature extractor followed by a pooled linear head.

    Splitting the forward pass in two (``forward_features`` then
    ``forward_head``) gives Grad-CAM direct access to the last feature map.
    """

    def __init__(self, features: nn.Module, head: nn.Module, arch: str):
        super().__init__()
        self.features = features
        self.head = head
        self.arch = arch

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

    def forward_head(self, fmap: torch.Tensor) -> torch.Tensor:
        return self.head(fmap)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Class logits (not probabilities)."""
        return self.forward_head(self.forward_features(x))


def _custom_cnn(num_classes: int, hidden: int) -> DRClassifier:
    """The original project's network: three strided convolutions and three
    dense layers, trained from scratch. Batch-norm, dropout and a fixed-size
    pooling step were added so it trains stably at any input resolution."""

    def block(cin, cout, k, s):
        return [nn.Conv2d(cin, cout, k, s), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]

    features = nn.Sequential(*block(3, 32, 4, 4), *block(32, 64, 3, 2), *block(64, 128, 3, 2))
    head = nn.Sequential(
        nn.AdaptiveAvgPool2d(4), nn.Flatten(),
        nn.Linear(128 * 16, hidden), nn.ReLU(inplace=True), nn.Dropout(0.3),
        nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Dropout(0.3),
        nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
        nn.Linear(hidden, num_classes),
    )
    return DRClassifier(features, head, "custom_cnn")


def build_model(arch: str, num_classes: int | None = None, pretrained: bool = True) -> DRClassifier:
    """Create a model. ``pretrained`` loads ImageNet weights for the backbones."""
    num_classes = num_classes or Config.NUM_CLASSES
    if arch == "custom_cnn":
        return _custom_cnn(num_classes, Config.MODEL_PARAMS["cnn_hidden_dim"])

    from torchvision import models

    if arch == "mobilenet_v2":
        net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None)
    elif arch == "efficientnet_b0":
        net = models.efficientnet_b0(weights=None)
        if pretrained:
            # torchvision 0.16 pins a stale hash for this file and refuses to load it.
            # Fetch it ourselves and unpickle in tensors-only mode instead.
            url = models.EfficientNet_B0_Weights.IMAGENET1K_V1.url
            cache = Path(torch.hub.get_dir()) / "checkpoints" / url.rsplit("/", 1)[-1]
            if not cache.exists():
                cache.parent.mkdir(parents=True, exist_ok=True)
                torch.hub.download_url_to_file(url, str(cache), progress=False)
            net.load_state_dict(torch.load(cache, map_location="cpu", weights_only=True))
    else:
        raise ValueError(f"Unknown architecture '{arch}'. Choose from {ARCHS}.")
    head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                         nn.Linear(1280, num_classes))
    return DRClassifier(net.features, head, arch)


class GradCAM:
    """Gradient-weighted class activation maps (Selvaraju et al., 2017).

    Highlights the regions of the last convolutional feature map that most
    increase the score of a chosen class.
    """

    def __init__(self, model: DRClassifier):
        self.model = model

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(heatmap in [0, 1] at input resolution, class probabilities)``
        for a single normalised image tensor of shape ``(1, 3, H, W)``."""
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            fmap = self.model.forward_features(x)
        fmap = fmap.detach().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model.forward_head(fmap)
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1))
            self.model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()
        weights = fmap.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * fmap.detach()).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam.float(), size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max().clamp_min(1e-8)
        probs = torch.softmax(logits.detach().float(), dim=1)[0].cpu().numpy()
        self.model.zero_grad(set_to_none=True)
        self.model.train(was_training)
        return cam.cpu().numpy(), probs


def overlay_heatmap(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a ``[0, 1]`` heatmap over an RGB ``uint8`` image."""
    import cv2

    cam = cv2.resize(cam, (img_rgb.shape[1], img_rgb.shape[0]))
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    weight = (alpha * cam)[..., None]  # transparent where the model is not looking
    return (img_rgb * (1 - weight) + heat * weight).astype(np.uint8)
