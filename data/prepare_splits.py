"""Scan the raw image folders and create balanced 70/15/15 CSV data splits."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict
import os
import pandas as pd
from sklearn.model_selection import train_test_split

from configs.settings import PROJECT_ROOT, load_config


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Optional normalization for common PlantDoc folder names to align with PlantVillage classes
CLASS_ALIASES = {
    "apple leaf": "Apple___healthy",
    "apple rust leaf": "Apple___Cedar_apple_rust",
    "apple scab leaf": "Apple___Apple_scab",
    "bell_pepper leaf": "Pepper,_bell___healthy",
    "bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "corn rust leaf": "Corn_(maize)___Common_rust_",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
    "peach leaf": "Peach___healthy",
    "potato leaf early blight": "Potato___Early_blight",
    "potato leaf late blight": "Potato___Late_blight",
    "squash powdery mildew leaf": "Squash___Powdery_mildew",
    "strawberry leaf": "Strawberry___healthy",
    "tomato early blight leaf": "Tomato___Early_blight",
    "tomato leaf": "Tomato___healthy",
    "tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "tomato leaf late blight": "Tomato___Late_blight",
    "tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "tomato mold leaf": "Tomato___Leaf_Mold",
    "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
}


def normalize_class_name(folder_name: str) -> str:
    """Standardize class folder names across PlantVillage and PlantDoc."""
    cleaned = folder_name.strip()
    alias_key = cleaned.lower().replace("-", " ")
    return CLASS_ALIASES.get(alias_key, cleaned)


def collect_image_records(raw_dir: Path) -> pd.DataFrame:
    """Scan raw_dir recursively (following symlinks) using parent folder as class."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    records = []
    for root, _dirs, files in os.walk(raw_dir, followlinks=True):
        root_path = Path(root)
        if root_path == raw_dir:
            continue

        for fname in sorted(files):
            path = root_path / fname
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            rel_path = path.relative_to(raw_dir)
            raw_class = path.parent.name
            class_name = normalize_class_name(raw_class)
            source = rel_path.parts[0] if len(rel_path.parts) > 2 else "default"

            records.append(
                {
                    "rel_path": rel_path.as_posix(),
                    "class_name": class_name,
                    "source": source,
                }
            )

    if not records:
        raise ValueError(
            f"No image files found under {raw_dir}. "
            "Place class folders inside datasets/raw/ (e.g., datasets/raw/PlantVillage/<class>/*.jpg)."
        )

    return pd.DataFrame(records)

    if not records:
        raise ValueError(
            f"No image files found under {raw_dir}. "
            "Place class folders inside datasets/raw/ (e.g., datasets/raw/PlantVillage/<class>/*.jpg)."
        )

    return pd.DataFrame(records)


def compute_balanced_class_weights(train_df: pd.DataFrame, num_classes: int) -> Dict[str, float]:
    """Compute inverse-frequency weights strictly from the training split: N / (K * N_c)."""
    total_samples = len(train_df)
    counts = train_df["label"].value_counts().to_dict()

    weights: Dict[str, float] = {}
    for idx in range(num_classes):
        count = counts.get(idx, 0)
        if count == 0:
            raise ValueError(f"Class index {idx} has 0 samples in the training split.")
        weights[str(idx)] = round(total_samples / (num_classes * count), 6)
    return weights


def create_stratified_splits(
    raw_dir: Path,
    splits_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate stratified train/val/test CSV manifests, class map, and class weights."""
    if round(train_ratio + val_ratio + test_ratio, 6) != 1.0:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    df = collect_image_records(raw_dir)

    # Ensure every class has enough images for two-step stratified splitting
    class_counts = df["class_name"].value_counts()
    too_small = class_counts[class_counts < 7]
    if not too_small.empty:
        raise ValueError(
            f"Classes with fewer than 7 images cannot be stratified 70/15/15: {too_small.to_dict()}"
        )

    classes = sorted(df["class_name"].unique())
    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    df["label"] = df["class_name"].map(class_to_idx)

    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df["label"],
        random_state=seed,
    )

    relative_test_ratio = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["label"],
        random_state=seed,
    )

    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df.reset_index(drop=True).to_csv(splits_dir / "train.csv", index=False)
    val_df.reset_index(drop=True).to_csv(splits_dir / "val.csv", index=False)
    test_df.reset_index(drop=True).to_csv(splits_dir / "test.csv", index=False)

    with (splits_dir / "class_to_idx.json").open("w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, indent=2)

    class_weights = compute_balanced_class_weights(train_df, num_classes=len(classes))
    with (splits_dir / "class_weights.json").open("w", encoding="utf-8") as f:
        json.dump(class_weights, f, indent=2)

    return {
        "total_images": len(df),
        "num_classes": len(classes),
        "train_count": len(train_df),
        "val_count": len(val_df),
        "test_count": len(test_df),
        "class_weights": class_weights,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create stratified 70/15/15 dataset splits.")
    parser.add_argument("--raw-dir", type=str, default=None, help="Override raw dataset directory")
    parser.add_argument("--splits-dir", type=str, default=None, help="Override output splits directory")
    args = parser.parse_args()

    cfg = load_config()
    raw_dir = Path(args.raw_dir) if args.raw_dir else PROJECT_ROOT / cfg["data"]["raw_dir"]
    splits_dir = Path(args.splits_dir) if args.splits_dir else PROJECT_ROOT / cfg["data"]["splits_dir"]
    ratios = cfg["data"]["split_ratios"]

    summary = create_stratified_splits(
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        train_ratio=ratios["train"],
        val_ratio=ratios["val"],
        test_ratio=ratios["test"],
        seed=cfg["project"]["seed"],
    )

    print("=== Stratified Split Complete ===")
    print(f"Total images : {summary['total_images']}")
    print(f"Classes      : {summary['num_classes']}")
    print(
        f"Train / Val / Test: {summary['train_count']} / "
        f"{summary['val_count']} / {summary['test_count']}"
    )
    print(f"Saved manifests & weights to: {splits_dir}")


if __name__ == "__main__":
    main()