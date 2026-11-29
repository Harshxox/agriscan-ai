"""Transfer-learning models for the MobileNetV3 edge track and EfficientNetV2 cloud track."""

from typing import Any, Dict, List, Optional, Tuple

import timm
import torch
import torch.nn as nn

from models.custom_cnn import AgriScanCNN


# Map clean config/CLI keys to canonical timm ImageNet-1k backbones
TIMM_BACKBONE_REGISTRY: Dict[str, str] = {
    "mobilenet": "mobilenetv3_large_100",
    "edge": "mobilenetv3_large_100",
    "mobilenet_v3_large": "mobilenetv3_large_100",
    "efficientnet": "tf_efficientnetv2_b0",
    "cloud": "tf_efficientnetv2_b0",
    "efficientnet_v2_b0": "tf_efficientnetv2_b0",
}


class TransferLeafClassifier(nn.Module):
    """Production transfer-learning wrapper supporting 2-stage fine-tuning and Grad-CAM."""

    def __init__(
        self,
        backbone_key: str,
        num_classes: int = 38,
        pretrained: bool = True,
        drop_rate: float = 0.2,
    ) -> None:
        super().__init__()
        normalized_key = backbone_key.lower().strip()
        if normalized_key not in TIMM_BACKBONE_REGISTRY:
            raise ValueError(
                f"Unsupported backbone '{backbone_key}'. "
                f"Valid options: {sorted(TIMM_BACKBONE_REGISTRY.keys())}"
            )

        self.backbone_key = normalized_key
        self.timm_name = TIMM_BACKBONE_REGISTRY[normalized_key]
        self.backbone = timm.create_model(
            self.timm_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )
        self._cached_gradcam_layer: Optional[nn.Module] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def _head_param_ids(self) -> set[int]:
        """Collect parameter IDs belonging to the classification head."""
        classifier = self.backbone.get_classifier()
        if isinstance(classifier, nn.Module):
            return {id(p) for p in classifier.parameters()}
        # Fallback if a timm model returns a layer name string
        if isinstance(classifier, str):
            head_module = dict(self.backbone.named_modules()).get(classifier)
            if head_module is not None:
                return {id(p) for p in head_module.parameters()}
        raise RuntimeError(f"Unable to resolve classifier head for {self.timm_name}")

    def freeze_backbone(self) -> None:
        """Stage 1: Freeze the entire ImageNet backbone; train only the 38-class head."""
        head_ids = self._head_param_ids()
        for param in self.backbone.parameters():
            param.requires_grad = id(param) in head_ids

    def unfreeze_top_fraction(self, fraction: float = 0.25) -> None:
        """Stage 2: Keep head trainable and gently unfreeze the top fraction of backbone layers."""
        if not (0.0 < fraction <= 1.0):
            raise ValueError(f"fraction must be in (0.0, 1.0], got {fraction}")

        # Start from Stage 1 state so the head stays trainable and lower layers stay frozen
        self.freeze_backbone()
        head_ids = self._head_param_ids()

        # Collect ordered leaf modules that own direct backbone parameters
        backbone_leaf_modules: List[nn.Module] = []
        for module in self.backbone.modules():
            direct_params = list(module.parameters(recurse=False))
            if not direct_params:
                continue
            if all(id(p) in head_ids for p in direct_params):
                continue
            backbone_leaf_modules.append(module)

        unfreeze_count = max(1, int(round(len(backbone_leaf_modules) * fraction)))
        for module in backbone_leaf_modules[-unfreeze_count:]:
            for param in module.parameters(recurse=False):
                param.requires_grad = True

    def get_gradcam_target_layer(self, img_size: int = 224) -> nn.Module:
        """Return the last Conv2d layer that preserves a 2D spatial feature map (H > 1, W > 1)."""
        if self._cached_gradcam_layer is not None:
            return self._cached_gradcam_layer

        spatial_convs: List[nn.Module] = []
        hooks = []

        def _make_hook(layer: nn.Module):
            def _hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                if isinstance(out, torch.Tensor) and out.ndim == 4:
                    if out.shape[2] > 1 and out.shape[3] > 1:
                        spatial_convs.append(layer)

            return _hook

        for module in self.backbone.modules():
            if isinstance(module, nn.Conv2d):
                hooks.append(module.register_forward_hook(_make_hook(module)))

        was_training = self.training
        device = next(self.parameters()).device
        try:
            self.eval()
            with torch.no_grad():
                dummy = torch.zeros(1, 3, img_size, img_size, device=device)
                _ = self.backbone(dummy)
        finally:
            for h in hooks:
                h.remove()
            self.train(was_training)

        if not spatial_convs:
            raise RuntimeError(f"No spatial Conv2d layer found for {self.timm_name}")

        self._cached_gradcam_layer = spatial_convs[-1]
        return self._cached_gradcam_layer

    def count_parameters(self) -> Tuple[int, int]:
        """Return (total_params, trainable_params)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


def build_model(
    model_name: str,
    cfg: Dict[str, Any],
    num_classes: Optional[int] = None,
    pretrained: Optional[bool] = None,
) -> nn.Module:
    """Unified factory for all three AgriScan AI tracks (custom, mobilenet, efficientnet)."""
    key = model_name.lower().strip()
    n_classes = num_classes if num_classes is not None else cfg["data"]["num_classes"]

    if key in {"custom", "custom_cnn", "baseline"}:
        custom_cfg = cfg["models"]["custom_cnn"]
        return AgriScanCNN(
            num_classes=n_classes,
            filters=custom_cfg["filters"],
            kernel_size=custom_cfg["kernel_size"],
            dropout=custom_cfg["dropout"],
        )

    if key in {"mobilenet", "edge", "mobilenet_v3_large"}:
        edge_cfg = cfg["models"]["edge_track"]
        use_pretrained = edge_cfg["pretrained"] if pretrained is None else pretrained
        return TransferLeafClassifier(
            backbone_key=edge_cfg["backbone"],
            num_classes=n_classes,
            pretrained=use_pretrained,
        )

    if key in {"efficientnet", "cloud", "efficientnet_v2_b0"}:
        cloud_cfg = cfg["models"]["cloud_track"]
        use_pretrained = cloud_cfg["pretrained"] if pretrained is None else pretrained
        return TransferLeafClassifier(
            backbone_key=cloud_cfg["backbone"],
            num_classes=n_classes,
            pretrained=use_pretrained,
        )

    raise ValueError(
        f"Unknown model_name '{model_name}'. Expected one of: custom, mobilenet, efficientnet."
    )