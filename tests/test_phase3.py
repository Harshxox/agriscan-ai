import torch
import torch.nn as nn

from configs.settings import load_config, seed_everything
from models.transfer_models import TransferLeafClassifier, build_model


def _inspect_gradcam_layer(model: nn.Module, x: torch.Tensor) -> tuple[int, ...]:
    """Attach a temporary forward hook to confirm the target layer emits a 2D spatial map."""
    target_layer = model.get_gradcam_target_layer()
    assert isinstance(target_layer, nn.Conv2d), "Grad-CAM target must be an nn.Conv2d layer."

    captured = []
    handle = target_layer.register_forward_hook(lambda _m, _i, out: captured.append(out.shape))
    try:
        model.eval()
        with torch.no_grad():
            _ = model(x)
    finally:
        handle.remove()

    shape = tuple(captured[0])
    assert len(shape) == 4 and shape[2] > 1 and shape[3] > 1, (
        f"Grad-CAM layer must preserve spatial dims (H>1, W>1), got {shape}"
    )
    return shape


def main() -> None:
    print("=== Phase 3 Dual-Track CNN Architecture Verification ===")
    cfg = load_config()
    seed_everything(cfg["project"]["seed"])

    num_classes = cfg["data"]["num_classes"]
    img_size = cfg["data"]["img_size"]
    dummy_batch = torch.randn(2, 3, img_size, img_size)

    # Use pretrained=False during offline unit tests so verification stays instant
    for name in ("custom", "mobilenet", "efficientnet"):
        model = build_model(name, cfg, num_classes=num_classes, pretrained=False)
        model.eval()
        with torch.no_grad():
            logits = model(dummy_batch)

        assert logits.shape == (2, num_classes), (
            f"{name}: expected output {(2, num_classes)}, got {tuple(logits.shape)}"
        )

        fmap_shape = _inspect_gradcam_layer(model, dummy_batch[:1])
        total_params, trainable_all = model.count_parameters()

        if isinstance(model, TransferLeafClassifier):
            # Verify Stage 1 (frozen backbone)
            model.freeze_backbone()
            _, stage1_trainable = model.count_parameters()
            assert 0 < stage1_trainable < total_params, (
                f"{name}: Stage 1 freeze failed ({stage1_trainable}/{total_params})"
            )

            # Verify Stage 2 (unfreeze top 25%)
            frac = cfg["training"]["transfer_unfreeze_fraction"]
            model.unfreeze_top_fraction(frac)
            _, stage2_trainable = model.count_parameters()
            assert stage1_trainable < stage2_trainable < total_params, (
                f"{name}: Stage 2 unfreeze failed ({stage1_trainable} -> {stage2_trainable} / {total_params})"
            )

            print(
                f"[PASS] {name:<13} | out: {tuple(logits.shape)} | "
                f"total: {total_params:>9,} | stage1: {stage1_trainable:>6,} | "
                f"stage2(25%): {stage2_trainable:>9,} | gradcam map: {fmap_shape}"
            )
        else:
            assert trainable_all == total_params
            print(
                f"[PASS] {name:<13} | out: {tuple(logits.shape)} | "
                f"total: {total_params:>9,} | trainable: {trainable_all:>9,} | "
                f"gradcam map: {fmap_shape}"
            )

    print("\nPhase 3 COMPLETE. Ready for Phase 4.")


if __name__ == "__main__":
    main()