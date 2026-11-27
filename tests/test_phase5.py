import cv2
import numpy as np
from PIL import Image
import torch

from configs.settings import PROJECT_ROOT, load_config, seed_everything
from data.dataset import get_transforms
from models.transfer_models import build_model
from xai.gradcam import GradCAM, encode_rgb_to_base64_png
from xai.ood_gate import check_image_quality, check_prediction_ood


def _make_synthetic_diseased_leaf(size: int = 224) -> np.ndarray:
    """Generate a sharp synthetic green leaf with dark brown fungal blight spots (BGR)."""
    img = np.full((size, size, 3), (35, 40, 35), dtype=np.uint8)  # Dark soil background

    # Green leaf blade (BGR)
    cv2.ellipse(img, (112, 112), (82, 56), -20, 0, 360, (35, 165, 55), -1)
    # Leaf midrib & veins for sharp texture
    cv2.line(img, (40, 138), (184, 86), (60, 200, 90), 2)
    for offset in (-30, -10, 10, 30):
        cv2.line(img, (112 + offset, 112 - offset // 3), (125 + offset, 72), (55, 190, 80), 1)
        cv2.line(img, (112 + offset, 112 - offset // 3), (100 + offset, 152), (55, 190, 80), 1)

    # Dark fungal blight lesions with yellow halos
    for center, radius in [((88, 105), 14), ((135, 120), 11), ((118, 92), 9)]:
        cv2.circle(img, center, radius + 4, (40, 190, 195), -1)  # Yellow halo
        cv2.circle(img, center, radius, (25, 45, 75), -1)       # Brown necrotic lesion
        cv2.circle(img, center, radius // 2, (15, 25, 45), -1)

    return img


def main() -> None:
    print("=== Phase 5 OOD Safety Gate & Grad-CAM Verification ===")
    cfg = load_config()
    seed_everything(cfg["project"]["seed"])

    # 1. Test Image Quality Gate (blurry vs non-leaf vs valid leaf)
    leaf_bgr = _make_synthetic_diseased_leaf()
    valid_res = check_image_quality(leaf_bgr, cfg)
    assert valid_res.passed, f"Expected sharp leaf to pass, got: {valid_res}"
    print(f"[PASS] Valid leaf accepted   | metrics: {valid_res.metrics}")

    blurry_bgr = cv2.GaussianBlur(leaf_bgr, (31, 31), 0)
    blur_res = check_image_quality(blurry_bgr, cfg)
    assert not blur_res.passed, f"Expected blurry image to fail, got: {blur_res}"
    print(f"[PASS] Blurry photo rejected | metrics: {blur_res.metrics}")

    # Sharp blue/white checkerboard (high sharpness, zero foliage)
    non_leaf_bgr = np.zeros((224, 224, 3), dtype=np.uint8)
    for y in range(0, 224, 16):
        for x in range(0, 224, 16):
            color = (220, 80, 40) if ((x // 16 + y // 16) % 2 == 0) else (235, 235, 240)
            non_leaf_bgr[y : y + 16, x : x + 16] = color
    non_leaf_res = check_image_quality(non_leaf_bgr, cfg)
    assert not non_leaf_res.passed, f"Expected non-leaf image to fail, got: {non_leaf_res}"
    print(f"[PASS] Non-leaf rejected     | metrics: {non_leaf_res.metrics}")

    # 2. Test Post-Inference OOD Gate (uniform logits vs confident logits across 38 classes)
    num_classes = cfg["data"]["num_classes"]
    uncertain_logits = torch.zeros(1, num_classes)
    ood_fail = check_prediction_ood(uncertain_logits, cfg)
    assert not ood_fail.passed, f"Expected uniform logits to be rejected, got: {ood_fail}"
    print(f"[PASS] Uncertain OOD blocked | metrics: {ood_fail.metrics}")

    confident_logits = torch.full((1, num_classes), -2.0)
    confident_logits[0, 5] = 6.0
    ood_pass = check_prediction_ood(confident_logits, cfg)
    assert ood_pass.passed, f"Expected confident logits to pass, got: {ood_pass}"
    print(f"[PASS] Confident pred passed | metrics: {ood_pass.metrics}")

    # 3. Test Grad-CAM across all 3 architectures + verify zero hook leaks
    leaf_rgb = cv2.cvtColor(leaf_bgr, cv2.COLOR_BGR2RGB)
    tf = get_transforms(
        img_size=cfg["data"]["img_size"],
        mean=tuple(cfg["data"]["imagenet_mean"]),
        std=tuple(cfg["data"]["imagenet_std"]),
        is_train=False,
    )
    input_tensor = tf(Image.fromarray(leaf_rgb))

    saved_overlay = None
    for name in ("custom", "mobilenet", "efficientnet"):
        model = build_model(name, cfg, num_classes=num_classes, pretrained=False)
        target_layer = model.get_gradcam_target_layer()
        cam_engine = GradCAM(model, target_layer=target_layer)

        out = cam_engine.generate(
            input_tensor=input_tensor,
            orig_rgb=leaf_rgb,
            alpha=cfg["xai"]["heatmap_alpha"],
        )

        assert out.heatmap.shape == (224, 224), f"{name}: unexpected heatmap shape {out.heatmap.shape}"
        assert out.overlay_rgb.shape == (224, 224, 3), f"{name}: unexpected overlay shape"
        assert 0.0 <= float(out.heatmap.min()) <= float(out.heatmap.max()) <= 1.0
        assert len(target_layer._forward_hooks) == 0, f"{name}: forward hook leaked!"

        b64 = encode_rgb_to_base64_png(out.overlay_rgb)
        assert len(b64) > 100, f"{name}: base64 PNG encoding looks empty"

        if name == "mobilenet":
            saved_overlay = out.overlay_rgb

        print(
            f"[PASS] Grad-CAM {name:<12} | pred: {out.class_idx:02d} | "
            f"heatmap: {out.heatmap.shape} | hooks_left: 0 | b64_len: {len(b64)}"
        )

    # Save a side-by-side preview (Original | Grad-CAM Overlay) for visual inspection in VS Code
    reports_dir = PROJECT_ROOT / cfg["artifacts"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    preview_rgb = np.hstack([leaf_rgb, saved_overlay])
    preview_path = reports_dir / "phase5_gradcam_sample.png"
    cv2.imwrite(str(preview_path), cv2.cvtColor(preview_rgb, cv2.COLOR_RGB2BGR))
    print(f"[PASS] Saved visual Grad-CAM preview to: {preview_path}")

    print("\nPhase 5 COMPLETE. Ready for Phase 6.")


if __name__ == "__main__":
    main()