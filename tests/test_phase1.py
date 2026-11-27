import importlib
from pathlib import Path

import torch

from configs.settings import PROJECT_ROOT, get_device, load_config, seed_everything


REQUIRED_PACKAGES = [
    "torch",
    "torchvision",
    "timm",
    "cv2",
    "PIL",
    "numpy",
    "pandas",
    "sklearn",
    "matplotlib",
    "seaborn",
    "yaml",
    "onnx",
    "onnxruntime",
    "fastapi",
    "uvicorn",
    "streamlit",
]


def main() -> None:
    print("=== Phase 1 Environment & Config Verification ===")

    # 1. Check imports
    missing = []
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
        except ImportError:
            missing.append(pkg)

    if missing:
        raise RuntimeError(f"Missing packages: {', '.join(missing)}")
    print(f"[PASS] All {len(REQUIRED_PACKAGES)} required packages imported.")

    # 2. Check config integrity
    cfg = load_config()
    seed_everything(cfg["project"]["seed"])

    ratios = cfg["data"]["split_ratios"]
    ratio_sum = round(ratios["train"] + ratios["val"] + ratios["test"], 4)
    assert ratio_sum == 1.0, f"Split ratios must sum to 1.0, got {ratio_sum}"
    assert cfg["data"]["img_size"] == 224, "img_size must be 224"
    assert cfg["data"]["num_classes"] == 38, "num_classes must be 38"
    print(f"[PASS] Config loaded: {cfg['project']['name']} | 224x224 | 38 classes | split {ratios}")

    # 3. Check PyTorch tensor execution
    device = get_device()
    dummy = torch.randn(2, 3, 224, 224, device=device)
    assert dummy.shape == (2, 3, 224, 224)
    print(f"[PASS] PyTorch {torch.__version__} operational on device: {device}")

    # 4. Check core directories
    for folder in ["configs", "data", "models", "training", "xai", "export", "backend", "frontend"]:
        assert (PROJECT_ROOT / folder).is_dir(), f"Missing directory: {folder}"
    print("[PASS] All project directories present.")
    print("\nPhase 1 COMPLETE. Ready for Phase 2.")


if __name__ == "__main__":
    main()