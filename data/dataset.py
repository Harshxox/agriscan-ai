"""Data transforms, image loading, class weights, and training DataLoaders."""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from configs.settings import PROJECT_ROOT


def get_transforms(
    img_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    is_train: bool = True,
) -> transforms.Compose:
    """Build PyTorch transforms with online field augmentation for training."""
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.80, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.RandomRotation(degrees=20),
                transforms.ColorJitter(
                    brightness=0.25,
                    contrast=0.25,
                    saturation=0.25,
                    hue=0.05,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class LeafDiseaseDataset(Dataset):
    """PyTorch Dataset backed by OpenCV image loading and CSV split manifests."""

    def __init__(
        self,
        csv_path: Path | str,
        raw_dir: Path | str,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.raw_dir = Path(raw_dir)
        self.transform = transform

        if not self.csv_path.exists():
            raise FileNotFoundError(f"Split manifest not found: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = self.raw_dir / row["rel_path"]

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise RuntimeError(f"OpenCV failed to read image: {img_path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        if self.transform is not None:
            tensor = self.transform(pil_img)
        else:
            tensor = transforms.ToTensor()(pil_img)

        label = int(row["label"])
        return tensor, label


def load_class_weights(
    weights_path: Path | str,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Load class_weights.json as a float32 tensor ordered by class index."""
    path = Path(weights_path)
    if not path.exists():
        raise FileNotFoundError(f"Class weights file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        weight_map: Dict[str, float] = json.load(f)

    ordered = [weight_map[str(i)] for i in range(len(weight_map))]
    tensor = torch.tensor(ordered, dtype=torch.float32)
    return tensor.to(device) if device is not None else tensor


def build_dataloaders(
    cfg: Dict[str, Any],
    raw_dir: Optional[Path | str] = None,
    splits_dir: Optional[Path | str] = None,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
) -> Dict[str, DataLoader]:
    """Create train, val, and test DataLoaders from central YAML config."""
    resolved_raw = Path(raw_dir) if raw_dir else PROJECT_ROOT / cfg["data"]["raw_dir"]
    resolved_splits = Path(splits_dir) if splits_dir else PROJECT_ROOT / cfg["data"]["splits_dir"]

    img_size = cfg["data"]["img_size"]
    mean = tuple(cfg["data"]["imagenet_mean"])
    std = tuple(cfg["data"]["imagenet_std"])
    bs = batch_size if batch_size is not None else cfg["training"]["batch_size"]
    workers = num_workers if num_workers is not None else cfg["training"]["num_workers"]
    pin_memory = torch.cuda.is_available()

    train_ds = LeafDiseaseDataset(
        csv_path=resolved_splits / "train.csv",
        raw_dir=resolved_raw,
        transform=get_transforms(img_size, mean, std, is_train=True),
    )
    val_ds = LeafDiseaseDataset(
        csv_path=resolved_splits / "val.csv",
        raw_dir=resolved_raw,
        transform=get_transforms(img_size, mean, std, is_train=False),
    )
    test_ds = LeafDiseaseDataset(
        csv_path=resolved_splits / "test.csv",
        raw_dir=resolved_raw,
        transform=get_transforms(img_size, mean, std, is_train=False),
    )

    return {
        "train": DataLoader(
            train_ds,
            batch_size=bs,
            shuffle=True,
            num_workers=workers,
            pin_memory=pin_memory,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=bs,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin_memory,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=bs,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin_memory,
        ),
    }