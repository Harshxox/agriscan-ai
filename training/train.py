"""Train the custom CNN or two transfer-learning models and save the best checkpoints."""

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.settings import PROJECT_ROOT, get_device, load_config, seed_everything
from data.dataset import build_dataloaders, load_class_weights
from models.transfer_models import TransferLeafClassifier, build_model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> float:
    """Run one training epoch and return average loss."""
    model.train()
    running_loss = 0.0
    total_samples = 0
    use_amp = scaler is not None and device.type == "cuda"

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

    return running_loss / max(1, total_samples)


@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model on a validation/test loader and compute loss, Accuracy, Macro F1, Macro Recall."""
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    for images, labels in tqdm(loader, desc="Val  ", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        preds = logits.argmax(dim=1)
        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(labels.cpu().tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    return {
        "loss": running_loss / max(1, total_samples),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _run_stage(
    stage_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    device: torch.device,
    checkpoint_path: Path,
    checkpoint_meta: Dict[str, Any],
    best_val_f1: float,
) -> Tuple[float, List[Dict[str, Any]]]:
    """Train one stage with AdamW + CosineAnnealingLR + Early Stopping."""
    # Only optimize trainable parameters so frozen layers do not receive weight decay
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    stage_history: List[Dict[str, Any]] = []
    epochs_without_improve = 0

    for epoch in range(1, epochs + 1):
        start_t = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_metrics = validate_epoch(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        elapsed = time.perf_counter() - start_t

        record = {
            "stage": stage_name,
            "epoch": epoch,
            "lr": round(current_lr, 8),
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_accuracy": round(val_metrics["accuracy"], 5),
            "val_macro_f1": round(val_metrics["macro_f1"], 5),
            "val_macro_recall": round(val_metrics["macro_recall"], 5),
            "seconds": round(elapsed, 2),
        }
        stage_history.append(record)

        improved = val_metrics["macro_f1"] > best_val_f1
        if improved:
            best_val_f1 = val_metrics["macro_f1"]
            epochs_without_improve = 0
            payload = {
                **checkpoint_meta,
                "best_val_macro_f1": best_val_f1,
                "best_stage": stage_name,
                "best_epoch": epoch,
                "state_dict": model.state_dict(),
            }
            torch.save(payload, checkpoint_path)
            marker = " *saved*"
        else:
            epochs_without_improve += 1
            marker = ""

        print(
            f"[{stage_name}] Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss: {train_loss:.4f} | val_loss: {val_metrics['loss']:.4f} | "
            f"val_f1: {val_metrics['macro_f1']:.4f} | val_rec: {val_metrics['macro_recall']:.4f} | "
            f"lr: {current_lr:.2e} | {elapsed:.1f}s{marker}"
        )

        if epochs_without_improve >= patience:
            print(f"[{stage_name}] Early stopping triggered after {patience} epochs without F1 gain.")
            break

    return best_val_f1, stage_history


def train_model(
    model_name: str,
    cfg: Dict[str, Any],
    raw_dir: Optional[Path | str] = None,
    splits_dir: Optional[Path | str] = None,
    checkpoints_dir: Optional[Path | str] = None,
    reports_dir: Optional[Path | str] = None,
    pretrained: Optional[bool] = None,
    custom_epochs: Optional[int] = None,
    stage1_epochs: Optional[int] = None,
    stage2_epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Train custom CNN or 2-stage transfer model and save best checkpoint + history."""
    seed_everything(cfg["project"]["seed"])
    device = get_device()

    resolved_raw = Path(raw_dir) if raw_dir else PROJECT_ROOT / cfg["data"]["raw_dir"]
    resolved_splits = Path(splits_dir) if splits_dir else PROJECT_ROOT / cfg["data"]["splits_dir"]
    resolved_ckpt_dir = (
        Path(checkpoints_dir) if checkpoints_dir else PROJECT_ROOT / cfg["artifacts"]["checkpoints_dir"]
    )
    resolved_reports_dir = (
        Path(reports_dir) if reports_dir else PROJECT_ROOT / cfg["artifacts"]["reports_dir"]
    )
    resolved_ckpt_dir.mkdir(parents=True, exist_ok=True)
    resolved_reports_dir.mkdir(parents=True, exist_ok=True)

    with (resolved_splits / "class_to_idx.json").open("r", encoding="utf-8") as f:
        class_to_idx: Dict[str, int] = json.load(f)
    num_classes = len(class_to_idx)

    loaders = build_dataloaders(
        cfg=cfg,
        raw_dir=resolved_raw,
        splits_dir=resolved_splits,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    if cfg["training"]["use_weighted_loss"]:
        class_weights = load_class_weights(resolved_splits / "class_weights.json", device=device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    model = build_model(
        model_name=model_name,
        cfg=cfg,
        num_classes=num_classes,
        pretrained=pretrained,
    ).to(device)

    normalized_name = model_name.lower().strip()
    checkpoint_path = resolved_ckpt_dir / f"{normalized_name}_best.pt"
    history_path = resolved_reports_dir / f"{normalized_name}_history.json"
    checkpoint_meta = {
        "model_name": normalized_name,
        "num_classes": num_classes,
        "img_size": cfg["data"]["img_size"],
        "class_to_idx": class_to_idx,
    }

    t_cfg = cfg["training"]
    weight_decay = t_cfg["weight_decay"]
    patience = t_cfg["early_stopping_patience"]
    best_val_f1 = -1.0
    full_history: List[Dict[str, Any]] = []

    print(f"=== Training '{normalized_name}' on {device} ({num_classes} classes) ===")

    if isinstance(model, TransferLeafClassifier):
        # Stage 1: Frozen ImageNet backbone, train head only
        s1_epochs = stage1_epochs if stage1_epochs is not None else t_cfg["transfer_stage1_epochs"]
        model.freeze_backbone()
        total_p, train_p = model.count_parameters()
        print(f"Stage 1 (Frozen Backbone): {train_p:,} / {total_p:,} trainable params")
        best_val_f1, s1_hist = _run_stage(
            stage_name="stage1_head",
            model=model,
            train_loader=loaders["train"],
            val_loader=loaders["val"],
            criterion=criterion,
            epochs=s1_epochs,
            lr=t_cfg["transfer_stage1_lr"],
            weight_decay=weight_decay,
            patience=patience,
            device=device,
            checkpoint_path=checkpoint_path,
            checkpoint_meta=checkpoint_meta,
            best_val_f1=best_val_f1,
        )
        full_history.extend(s1_hist)

        # Reload best Stage 1 head weights before gentle fine-tuning
        if checkpoint_path.exists():
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["state_dict"])

        # Stage 2: Unfreeze top 25% of backbone layers at lower LR
        s2_epochs = stage2_epochs if stage2_epochs is not None else t_cfg["transfer_stage2_epochs"]
        model.unfreeze_top_fraction(t_cfg["transfer_unfreeze_fraction"])
        total_p, train_p = model.count_parameters()
        print(f"Stage 2 (Fine-Tune Top 25%): {train_p:,} / {total_p:,} trainable params")
        best_val_f1, s2_hist = _run_stage(
            stage_name="stage2_finetune",
            model=model,
            train_loader=loaders["train"],
            val_loader=loaders["val"],
            criterion=criterion,
            epochs=s2_epochs,
            lr=t_cfg["transfer_stage2_lr"],
            weight_decay=weight_decay,
            patience=patience,
            device=device,
            checkpoint_path=checkpoint_path,
            checkpoint_meta=checkpoint_meta,
            best_val_f1=best_val_f1,
        )
        full_history.extend(s2_hist)
    else:
        c_epochs = custom_epochs if custom_epochs is not None else t_cfg["custom_epochs"]
        total_p, train_p = model.count_parameters()
        print(f"Baseline Training: {train_p:,} / {total_p:,} trainable params")
        best_val_f1, c_hist = _run_stage(
            stage_name="custom_baseline",
            model=model,
            train_loader=loaders["train"],
            val_loader=loaders["val"],
            criterion=criterion,
            epochs=c_epochs,
            lr=t_cfg["custom_lr"],
            weight_decay=weight_decay,
            patience=patience,
            device=device,
            checkpoint_path=checkpoint_path,
            checkpoint_meta=checkpoint_meta,
            best_val_f1=best_val_f1,
        )
        full_history.extend(c_hist)

    with history_path.open("w", encoding="utf-8") as f:
        json.dump(full_history, f, indent=2)

    print(f"Training finished | Best Val Macro F1: {best_val_f1:.4f} | Checkpoint: {checkpoint_path}")
    return {
        "model_name": normalized_name,
        "best_val_macro_f1": best_val_f1,
        "checkpoint_path": str(checkpoint_path),
        "history_path": str(history_path),
        "epochs_logged": len(full_history),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AgriScan AI CNN models.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["custom", "mobilenet", "efficientnet"],
        help="Model track to train.",
    )
    parser.add_argument("--raw-dir", type=str, default=None)
    parser.add_argument("--splits-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs for custom CNN.")
    parser.add_argument("--stage1-epochs", type=int, default=None, help="Override Stage 1 epochs.")
    parser.add_argument("--stage2-epochs", type=int, default=None, help="Override Stage 2 epochs.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet weights.")
    args = parser.parse_args()

    cfg = load_config()
    train_model(
        model_name=args.model,
        cfg=cfg,
        raw_dir=args.raw_dir,
        splits_dir=args.splits_dir,
        pretrained=False if args.no_pretrained else None,
        custom_epochs=args.epochs,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()