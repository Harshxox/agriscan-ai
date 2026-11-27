from pathlib import Path
import tempfile

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from configs.settings import load_config, seed_everything
from data.dataset import build_dataloaders, load_class_weights
from data.prepare_splits import create_stratified_splits


def _generate_dummy_dataset(raw_dir: Path) -> None:
    """Create a synthetic imbalanced multi-source leaf dataset for dry-run testing."""
    rng = np.random.default_rng(42)

    # Deliberately imbalanced counts across PlantVillage and PlantDoc subfolders
    plan = [
        ("PlantVillage", "Tomato___Early_blight", 50),
        ("PlantDoc", "Tomato Early Blight Leaf", 10),  # Merges with Tomato___Early_blight -> 60 total
        ("PlantVillage", "Tomato___Late_blight", 40),
        ("PlantVillage", "Potato___Early_blight", 30),
        ("PlantVillage", "Apple___Apple_scab", 20),
        ("PlantVillage", "Grape___Black_rot", 14),  # Rarest class
    ]

    for source, folder_name, count in plan:
        class_dir = raw_dir / source / folder_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            # Random green-tinted synthetic RGB leaf image (varying sizes to test resizing)
            h, w = int(rng.integers(180, 300)), int(rng.integers(180, 300))
            img = rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)
            img[:, :, 1] = np.clip(img[:, :, 1] + 40, 0, 255)  # Green channel boost (BGR)
            cv2.imwrite(str(class_dir / f"leaf_{i:03d}.jpg"), img)


def main() -> None:
    print("=== Phase 2 Data Pipeline & Augmentation Verification ===")
    cfg = load_config()
    seed_everything(cfg["project"]["seed"])

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        raw_dir = tmp_path / "raw"
        splits_dir = tmp_path / "splits"

        # 1. Generate synthetic PlantVillage + PlantDoc images
        _generate_dummy_dataset(raw_dir)

        # 2. Run stratified 70/15/15 split
        summary = create_stratified_splits(
            raw_dir=raw_dir,
            splits_dir=splits_dir,
            train_ratio=cfg["data"]["split_ratios"]["train"],
            val_ratio=cfg["data"]["split_ratios"]["val"],
            test_ratio=cfg["data"]["split_ratios"]["test"],
            seed=cfg["project"]["seed"],
        )

        assert summary["total_images"] == 164, f"Expected 164 images, got {summary['total_images']}"
        assert summary["num_classes"] == 5, (
            f"Expected 5 merged classes (PlantDoc alias should merge), got {summary['num_classes']}"
        )
        print(
            f"[PASS] Merged PlantVillage + PlantDoc aliases -> {summary['num_classes']} classes, "
            f"split {summary['train_count']}/{summary['val_count']}/{summary['test_count']}."
        )

        # 3. Verify zero leakage across splits
        train_paths = set(pd.read_csv(splits_dir / "train.csv")["rel_path"])
        val_paths = set(pd.read_csv(splits_dir / "val.csv")["rel_path"])
        test_paths = set(pd.read_csv(splits_dir / "test.csv")["rel_path"])
        assert train_paths.isdisjoint(val_paths)
        assert train_paths.isdisjoint(test_paths)
        assert val_paths.isdisjoint(test_paths)
        print("[PASS] Zero image overlap across Train / Val / Test splits.")

        # 4. Verify inverse-frequency class weights (rarest class gets highest weight)
        weights = load_class_weights(splits_dir / "class_weights.json")
        assert weights.shape == (5,), f"Unexpected weights shape: {weights.shape}"
        assert weights.max() > weights.min() * 3.0, "Expected strong imbalance weight scaling."
        criterion = nn.CrossEntropyLoss(weight=weights)
        dummy_logits = torch.randn(4, 5)
        dummy_targets = torch.tensor([0, 1, 2, 3])
        loss = criterion(dummy_logits, dummy_targets)
        assert torch.isfinite(loss), "Weighted Cross-Entropy Loss produced non-finite value."
        print(f"[PASS] Weighted Cross-Entropy ready | weights: {[round(w, 2) for w in weights.tolist()]}")

        # 5. Verify DataLoaders, OpenCV loading, 224x224 resize & ImageNet normalization
        loaders = build_dataloaders(
            cfg=cfg,
            raw_dir=raw_dir,
            splits_dir=splits_dir,
            batch_size=8,
            num_workers=0,
        )
        images, labels = next(iter(loaders["train"]))
        assert images.shape == (8, 3, 224, 224), f"Unexpected train batch shape: {images.shape}"
        assert labels.shape == (8,), f"Unexpected label shape: {labels.shape}"
        assert images.dtype == torch.float32
        assert images.min() < 0.0 and images.max() > 0.0, "Images do not appear ImageNet-normalized."

        val_images, _ = next(iter(loaders["val"]))
        assert val_images.shape[1:] == (3, 224, 224)
        print(
            f"[PASS] DataLoaders verified | batch shape: {tuple(images.shape)} | "
            f"range: [{images.min():.2f}, {images.max():.2f}]"
        )

    print("\nPhase 2 COMPLETE. Ready for Phase 3.")


if __name__ == "__main__":
    main()