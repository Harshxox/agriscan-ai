"""Test trained models and create accuracy, recall, F1, latency, and confusion-matrix reports."""

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
import torch

from configs.settings import PROJECT_ROOT, get_device, load_config
from data.dataset import build_dataloaders
from models.transfer_models import build_model


@torch.no_grad()
def measure_cpu_latency_ms(
    model: torch.nn.Module,
    img_size: int = 224,
    warmup: int = 5,
    runs: int = 20,
) -> float:
    """Measure average single-image inference latency (ms) strictly on CPU."""
    cpu_device = torch.device("cpu")
    model_cpu = model.to(cpu_device).eval()
    dummy = torch.randn(1, 3, img_size, img_size, device=cpu_device)

    for _ in range(warmup):
        _ = model_cpu(dummy)

    start = time.perf_counter()
    for _ in range(runs):
        _ = model_cpu(dummy)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / max(1, runs)


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_path: Path,
    title: str,
) -> None:
    """Render and save a clean confusion matrix PNG."""
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig_size = max(8, min(22, int(len(class_names) * 0.55)))

    plt.figure(figsize=(fig_size, fig_size))
    sns.heatmap(
        cm,
        annot=len(class_names) <= 15,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
    )
    plt.title(title)
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def evaluate_checkpoint(
    checkpoint_path: Path | str,
    cfg: Dict[str, Any],
    raw_dir: Optional[Path | str] = None,
    splits_dir: Optional[Path | str] = None,
    reports_dir: Optional[Path | str] = None,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    latency_runs: int = 20,
) -> Dict[str, Any]:
    """Evaluate a saved checkpoint on the held-out test split and save metrics + confusion matrix."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    resolved_raw = Path(raw_dir) if raw_dir else PROJECT_ROOT / cfg["data"]["raw_dir"]
    resolved_splits = Path(splits_dir) if splits_dir else PROJECT_ROOT / cfg["data"]["splits_dir"]
    resolved_reports = (
        Path(reports_dir) if reports_dir else PROJECT_ROOT / cfg["artifacts"]["reports_dir"]
    )
    resolved_reports.mkdir(parents=True, exist_ok=True)

    device = get_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model_name: str = ckpt["model_name"]
    num_classes: int = int(ckpt["num_classes"])
    img_size: int = int(ckpt.get("img_size", cfg["data"]["img_size"]))
    class_to_idx: Dict[str, int] = ckpt["class_to_idx"]
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]

    model = build_model(
        model_name=model_name,
        cfg=cfg,
        num_classes=num_classes,
        pretrained=False,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    loaders = build_dataloaders(
        cfg=cfg,
        raw_dir=resolved_raw,
        splits_dir=resolved_splits,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    all_preds: List[int] = []
    all_targets: List[int] = []
    with torch.no_grad():
        for images, labels in loaders["test"]:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(labels.tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))
    model_size_mb = ckpt_path.stat().st_size / (1024 * 1024)
    total_params, _ = model.count_parameters()
    cpu_latency_ms = measure_cpu_latency_ms(model, img_size=img_size, runs=latency_runs)

    cm_path = resolved_reports / f"{model_name}_confusion_matrix.png"
    save_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
        output_path=cm_path,
        title=f"AgriScan AI — {model_name} Test Confusion Matrix",
    )

    metrics = {
        "model_name": model_name,
        "test_samples": int(len(y_true)),
        "macro_f1": round(macro_f1, 4),
        "macro_recall": round(macro_recall, 4),
        "accuracy": round(accuracy, 4),
        "total_params": int(total_params),
        "model_size_mb": round(model_size_mb, 2),
        "cpu_latency_ms": round(cpu_latency_ms, 2),
        "confusion_matrix_path": str(cm_path),
    }

    eval_json_path = resolved_reports / f"{model_name}_eval.json"
    with eval_json_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"[EVAL] {model_name:<13} | Macro F1: {metrics['macro_f1']:.4f} | "
        f"Recall: {metrics['macro_recall']:.4f} | Acc: {metrics['accuracy']:.4f} | "
        f"Size: {metrics['model_size_mb']:.2f} MB | CPU: {metrics['cpu_latency_ms']:.2f} ms"
    )
    return metrics


def generate_ablation_table(reports_dir: Path | str) -> pd.DataFrame:
    """Combine all *_eval.json reports into a sorted ablation comparison CSV."""
    resolved = Path(reports_dir)
    eval_files = sorted(resolved.glob("*_eval.json"))
    if not eval_files:
        raise FileNotFoundError(f"No *_eval.json reports found in {resolved}")

    rows = []
    for path in eval_files:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        rows.append(
            {
                "Model": data["model_name"],
                "Macro_F1": data["macro_f1"],
                "Macro_Recall": data["macro_recall"],
                "Accuracy": data["accuracy"],
                "Params": data["total_params"],
                "Size_MB": data["model_size_mb"],
                "CPU_Latency_ms": data["cpu_latency_ms"],
            }
        )

    df = pd.DataFrame(rows).sort_values(by="Macro_F1", ascending=False).reset_index(drop=True)
    csv_path = resolved / "ablation_summary.csv"
    df.to_csv(csv_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained AgriScan AI checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to saved .pt checkpoint.")
    parser.add_argument("--raw-dir", type=str, default=None)
    parser.add_argument("--splits-dir", type=str, default=None)
    parser.add_argument("--reports-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config()
    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        cfg=cfg,
        raw_dir=args.raw_dir,
        splits_dir=args.splits_dir,
        reports_dir=args.reports_dir,
    )

    resolved_reports = (
        Path(args.reports_dir) if args.reports_dir else PROJECT_ROOT / cfg["artifacts"]["reports_dir"]
    )
    ablation_df = generate_ablation_table(resolved_reports)
    print("\n=== Ablation Summary ===")
    print(ablation_df.to_string(index=False))


if __name__ == "__main__":
    main()