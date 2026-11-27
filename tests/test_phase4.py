from pathlib import Path
import tempfile

import cv2
import numpy as np

from configs.settings import load_config, seed_everything
from data.prepare_splits import create_stratified_splits
from training.evaluate import evaluate_checkpoint, generate_ablation_table
from training.train import train_model


def _build_tiny_dataset(raw_dir: Path) -> None:
    """Create a tiny 4-class synthetic leaf dataset for fast CPU smoke testing."""
    rng = np.random.default_rng(42)
    classes = [
        "Tomato___Early_blight",
        "Tomato___Late_blight",
        "Potato___Early_blight",
        "Apple___healthy",
    ]
    for idx, cls_name in enumerate(classes):
        cls_dir = raw_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(12):
            img = rng.integers(20, 180, size=(224, 224, 3), dtype=np.uint8)
            # Slight per-class color tint so smoke-test models see structured input
            img[:, :, idx % 3] = np.clip(img[:, :, idx % 3] + 55, 0, 255)
            cv2.imwrite(str(cls_dir / f"sample_{i:02d}.jpg"), img)


def main() -> None:
    print("=== Phase 4 Training & Ablation Evaluation Smoke Test ===")
    cfg = load_config()
    seed_everything(cfg["project"]["seed"])

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        raw_dir = tmp_path / "raw"
        splits_dir = tmp_path / "splits"
        ckpt_dir = tmp_path / "checkpoints"
        reports_dir = tmp_path / "reports"

        _build_tiny_dataset(raw_dir)
        create_stratified_splits(raw_dir=raw_dir, splits_dir=splits_dir, seed=cfg["project"]["seed"])

        # 1. Smoke-test Custom 4-Block CNN (1 epoch)
        custom_res = train_model(
            model_name="custom",
            cfg=cfg,
            raw_dir=raw_dir,
            splits_dir=splits_dir,
            checkpoints_dir=ckpt_dir,
            reports_dir=reports_dir,
            custom_epochs=1,
            batch_size=8,
            num_workers=0,
        )
        assert Path(custom_res["checkpoint_path"]).exists()
        assert Path(custom_res["history_path"]).exists()

        # 2. Smoke-test 2-Stage Transfer Learning (MobileNetV3: 1 epoch Stage 1 + 1 epoch Stage 2)
        mobilenet_res = train_model(
            model_name="mobilenet",
            cfg=cfg,
            raw_dir=raw_dir,
            splits_dir=splits_dir,
            checkpoints_dir=ckpt_dir,
            reports_dir=reports_dir,
            pretrained=False,
            stage1_epochs=1,
            stage2_epochs=1,
            batch_size=8,
            num_workers=0,
        )
        assert Path(mobilenet_res["checkpoint_path"]).exists()
        assert mobilenet_res["epochs_logged"] == 2, "Expected 1 Stage-1 + 1 Stage-2 epoch logged."

        # 3. Run Phase-2 evaluation metrics on both checkpoints
        for res in (custom_res, mobilenet_res):
            metrics = evaluate_checkpoint(
                checkpoint_path=res["checkpoint_path"],
                cfg=cfg,
                raw_dir=raw_dir,
                splits_dir=splits_dir,
                reports_dir=reports_dir,
                batch_size=8,
                num_workers=0,
                latency_runs=5,
            )
            assert Path(metrics["confusion_matrix_path"]).exists()
            assert metrics["model_size_mb"] > 0.0
            assert metrics["cpu_latency_ms"] > 0.0

        # 4. Generate ablation comparison CSV
        ablation_df = generate_ablation_table(reports_dir)
        assert len(ablation_df) == 2
        assert (reports_dir / "ablation_summary.csv").exists()

        print("\n=== Smoke-Test Ablation Table ===")
        print(ablation_df.to_string(index=False))

    print("\nPhase 4 COMPLETE. Ready for Phase 5.")


if __name__ == "__main__":
    main()