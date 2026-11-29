"""Run the complete workflow: split data, train models, evaluate, compare, and export."""

import argparse
from pathlib import Path
from typing import List

from configs.settings import PROJECT_ROOT, load_config
from data.prepare_splits import create_stratified_splits
from export.export_onnx import export_checkpoint_to_onnx, quantize_onnx_static_int8
from export.export_tflite_int8 import (
    export_onnx_to_tflite_int8,
    is_tflite_toolchain_available,
)
from training.evaluate import evaluate_checkpoint, generate_ablation_table
from training.train import train_model


def run_full_pipeline(
    raw_dir: Path,
    splits_dir: Path,
    models: List[str],
    skip_splits: bool = False,
    export_edge: bool = True,
) -> None:
    """Execute end-to-end split, training, evaluation, ablation table, and model exports."""
    cfg = load_config()
    ratios = cfg["data"]["split_ratios"]

    if not skip_splits:
        print("\n[1/4] Creating stratified 70/15/15 dataset splits & class weights...")
        summary = create_stratified_splits(
            raw_dir=raw_dir,
            splits_dir=splits_dir,
            train_ratio=ratios["train"],
            val_ratio=ratios["val"],
            test_ratio=ratios["test"],
            seed=cfg["project"]["seed"],
        )
        print(
            f"Split complete: {summary['total_images']} images across {summary['num_classes']} classes "
            f"({summary['train_count']}/{summary['val_count']}/{summary['test_count']})."
        )

    checkpoints = {}
    print(f"\n[2/4] Training models: {models}")
    for model_name in models:
        res = train_model(
            model_name=model_name,
            cfg=cfg,
            raw_dir=raw_dir,
            splits_dir=splits_dir,
        )
        checkpoints[model_name] = Path(res["checkpoint_path"])

    print("\n[3/4] Running held-out Test Evaluation & Ablation Study...")
    reports_dir = PROJECT_ROOT / cfg["artifacts"]["reports_dir"]
    for model_name, ckpt_path in checkpoints.items():
        evaluate_checkpoint(
            checkpoint_path=ckpt_path,
            cfg=cfg,
            raw_dir=raw_dir,
            splits_dir=splits_dir,
            reports_dir=reports_dir,
        )

    ablation_df = generate_ablation_table(reports_dir)
    print("\n=== Phase-2 Ablation Summary ===")
    print(ablation_df.to_string(index=False))

    if export_edge:
        print("\n[4/4] Exporting Serving (ONNX) & Edge (INT8) Artifacts...")
        for model_name, ckpt_path in checkpoints.items():
            onnx_res = export_checkpoint_to_onnx(checkpoint_path=ckpt_path, cfg=cfg)
            if model_name == "mobilenet":
                quantize_onnx_static_int8(
                    fp32_onnx_path=onnx_res["onnx_path"],
                    cfg=cfg,
                    calibration_dir=raw_dir,
                )
                tf_ready, msg = is_tflite_toolchain_available()
                if tf_ready:
                    export_onnx_to_tflite_int8(
                        fp32_onnx_path=onnx_res["onnx_path"],
                        cfg=cfg,
                        calibration_dir=raw_dir,
                    )
                else:
                    print(f"[INFO] Skipping TFLite INT8: {msg}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete AgriScan AI split, 3-model ablation training, evaluation, and export pipeline."
    )
    parser.add_argument("--raw-dir", type=str, required=True, help="Directory with PlantVillage (+ PlantDoc) class folders.")
    parser.add_argument("--splits-dir", type=str, default="datasets/splits", help="Output directory for CSV splits.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["custom", "mobilenet", "efficientnet"],
        choices=["custom", "mobilenet", "efficientnet"],
        help="Model tracks to train and evaluate.",
    )
    parser.add_argument("--skip-splits", action="store_true", help="Reuse existing CSV splits in --splits-dir.")
    parser.add_argument("--no-export", action="store_true", help="Skip ONNX and INT8 export step.")
    args = parser.parse_args()

    run_full_pipeline(
        raw_dir=Path(args.raw_dir),
        splits_dir=Path(args.splits_dir),
        models=args.models,
        skip_splits=args.skip_splits,
        export_edge=not args.no_export,
    )


if __name__ == "__main__":
    main()