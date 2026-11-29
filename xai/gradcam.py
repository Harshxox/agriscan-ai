"""Grad-CAM explainability: find important image areas and create heatmap overlays."""

import base64
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn


@dataclass
class GradCAMOutput:
    """Container for prediction results alongside raw and overlaid Grad-CAM heatmaps."""

    class_idx: int
    confidence: float
    logits: torch.Tensor
    heatmap: np.ndarray        # Float32 array in [0, 1], shape (H, W)
    overlay_rgb: np.ndarray    # Uint8 RGB blended image, shape (H, W, 3)


class GradCAM:
    """Model-agnostic Grad-CAM generator for Custom CNN, MobileNetV3, and EfficientNetV2."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model
        self.target_layer = (
            target_layer if target_layer is not None else model.get_gradcam_target_layer()
        )

    def generate(
        self,
        input_tensor: torch.Tensor,
        orig_rgb: np.ndarray,
        target_class: Optional[int] = None,
        alpha: float = 0.45,
    ) -> GradCAMOutput:
        """Run forward/backward pass and return normalized lesion heatmap + blended RGB overlay."""
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)

        device = next(self.model.parameters()).device
        # Requiring grad on input ensures gradients always flow to target_layer even if weights are frozen
        x = input_tensor.detach().to(device).requires_grad_(True)

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def _forward_hook(_module: nn.Module, _inp: tuple, output: torch.Tensor) -> None:
            activations.append(output.detach())
            if output.requires_grad:
                output.register_hook(lambda grad: gradients.append(grad.detach()))

        was_training = self.model.training
        handle = self.target_layer.register_forward_hook(_forward_hook)

        try:
            self.model.eval()
            with torch.enable_grad():
                logits = self.model(x)
                probs = torch.softmax(logits, dim=1)

                if target_class is None:
                    class_idx = int(probs.argmax(dim=1).item())
                else:
                    class_idx = int(target_class)

                confidence = float(probs[0, class_idx].item())

                self.model.zero_grad(set_to_none=True)
                score = logits[0, class_idx]
                score.backward()
        finally:
            handle.remove()
            self.model.train(was_training)

        if not activations or not gradients:
            raise RuntimeError("Grad-CAM failed to capture activations or gradients.")

        acts = activations[0]   # (1, C, H_f, W_f)
        grads = gradients[0]    # (1, C, H_f, W_f)

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1)).squeeze(0)
        cam_max = cam.max()
        if cam_max > 0:
            cam = cam / (cam_max + 1e-8)

        heatmap_small = cam.cpu().numpy().astype(np.float32)
        h, w = orig_rgb.shape[:2]
        heatmap = cv2.resize(heatmap_small, (w, h), interpolation=cv2.INTER_CUBIC)
        heatmap = np.clip(heatmap, 0.0, 1.0)

        overlay_rgb = blend_heatmap(orig_rgb, heatmap, alpha=alpha)

        return GradCAMOutput(
            class_idx=class_idx,
            confidence=confidence,
            logits=logits.detach().cpu(),
            heatmap=heatmap,
            overlay_rgb=overlay_rgb,
        )


def blend_heatmap(
    orig_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Overlay a normalized [0, 1] heatmap onto an RGB leaf image using JET colormap."""
    heatmap_uint8 = np.uint8(np.clip(heatmap * 255.0, 0, 255))
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(orig_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)


def encode_rgb_to_base64_png(rgb_img: np.ndarray) -> str:
    """Encode an RGB uint8 image into a base64 PNG string for FastAPI JSON responses."""
    bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".png", bgr_img)
    if not ok:
        raise RuntimeError("Failed to encode image to PNG.")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")