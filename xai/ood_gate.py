"""Safety checks that reject poor photos and uncertain out-of-distribution predictions."""

from dataclasses import dataclass, field
from typing import Any, Dict

import cv2
import numpy as np
import torch


@dataclass
class OODResult:
    """Structured result returned by the pre-diagnosis and post-prediction safety gates."""

    passed: bool
    stage: str
    reason: str
    metrics: Dict[str, float] = field(default_factory=dict)


def compute_blur_score(img_bgr: np.ndarray, size: int = 224) -> float:
    """Compute resolution-normalized Laplacian variance (higher = sharper image)."""
    resized = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_foliage_ratio(img_bgr: np.ndarray, size: int = 224) -> float:
    """Estimate fraction of pixels in healthy green or yellow-brown diseased foliage HSV range."""
    resized = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    # OpenCV Hue range is [0, 179]:
    # Hue 15..95 covers yellow/brown blighted lesions through rich green healthy leaf tissue.
    lower_foliage = np.array([15, 30, 25], dtype=np.uint8)
    upper_foliage = np.array([95, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_foliage, upper_foliage)
    return float(np.count_nonzero(mask)) / float(mask.size)


def check_image_quality(img_bgr: np.ndarray, cfg: Dict[str, Any]) -> OODResult:
    """Pre-inference gate: reject blurry or non-leaf images before running the CNN."""
    if img_bgr is None or img_bgr.size == 0 or img_bgr.ndim != 3:
        return OODResult(
            passed=False,
            stage="image_quality",
            reason="Invalid or corrupted image file.",
        )

    xai_cfg = cfg["xai"]
    blur_thresh = float(xai_cfg["blur_laplacian_threshold"])
    min_foliage = float(xai_cfg["min_green_ratio"])

    blur_score = compute_blur_score(img_bgr)
    foliage_ratio = compute_foliage_ratio(img_bgr)
    metrics = {
        "blur_score": round(blur_score, 2),
        "foliage_ratio": round(foliage_ratio, 4),
    }

    if blur_score < blur_thresh:
        return OODResult(
            passed=False,
            stage="image_quality",
            reason=(
                f"Image is too blurry for reliable diagnosis "
                f"(sharpness {blur_score:.1f} < {blur_thresh:.1f}). Please retake in focus."
            ),
            metrics=metrics,
        )

    if foliage_ratio < min_foliage:
        return OODResult(
            passed=False,
            stage="image_quality",
            reason=(
                f"No plant leaf detected in frame "
                f"(foliage coverage {foliage_ratio * 100:.1f}% < {min_foliage * 100:.1f}%). "
                "Please upload a clear crop leaf photo."
            ),
            metrics=metrics,
        )

    return OODResult(
        passed=True,
        stage="image_quality",
        reason="Image passed sharpness and foliage checks.",
        metrics=metrics,
    )


def check_prediction_ood(logits: torch.Tensor, cfg: Dict[str, Any]) -> OODResult:
    """Post-inference gate: reject low-confidence or high-entropy out-of-distribution predictions."""
    if logits.ndim == 2:
        logits = logits[0]

    probs = torch.softmax(logits.detach().float(), dim=-1)
    max_conf = float(probs.max().item())
    entropy = float(-(probs * torch.log(probs.clamp(min=1e-12))).sum().item())

    xai_cfg = cfg["xai"]
    conf_thresh = float(xai_cfg["ood_confidence_threshold"])
    max_entropy = float(xai_cfg["ood_max_entropy"])
    metrics = {
        "max_confidence": round(max_conf, 4),
        "entropy": round(entropy, 4),
    }

    if max_conf < conf_thresh:
        return OODResult(
            passed=False,
            stage="prediction_ood",
            reason=(
                f"Low diagnostic confidence ({max_conf * 100:.1f}% < {conf_thresh * 100:.1f}%). "
                "Leaf may be out of distribution or obscured."
            ),
            metrics=metrics,
        )

    if entropy > max_entropy:
        return OODResult(
            passed=False,
            stage="prediction_ood",
            reason=(
                f"Uncertain multi-class prediction (entropy {entropy:.2f} > {max_entropy:.2f}). "
                "Please capture a closer, well-lit leaf photo."
            ),
            metrics=metrics,
        )

    return OODResult(
        passed=True,
        stage="prediction_ood",
        reason="Prediction passed OOD confidence and entropy checks.",
        metrics=metrics,
    )