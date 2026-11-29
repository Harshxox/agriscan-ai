"""Convert PyTorch checkpoints to ONNX and optionally reduce them with static INT8 quantization."""

import argparse
import inspect
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
import torch

from configs.settings import PROJECT_ROOT, load_config
from data.dataset import get_transforms
from models.transfer_models import build_model


class ImageCalibrationDataReader(CalibrationDataReader):
    """Feeds representative (1, 3, H, W) float32 tensors for static INT8 calibration."""

    def __init__(self, input_name: str, samples: List[np.ndarray]) -> None:
        self.input_name = input_name
        self._iter = iter([{self.input_name: sample} for sample in samples])

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        return next(self._iter, None)


def _measure_ort_latency_ms(
    session: ort.InferenceSession,
    dummy_np: np.ndarray,
    warmup: int = 5,
    runs: int = 20,
) -> float:
    """Measure average single-image CPU latency (ms) in ONNX Runtime."""
    input_name = session.get_inputs()[0].name
    for _ in range(warmup):
        _ = session.run(None, {input_name: dummy_np})

    start = time.perf_counter()
    for _ in range(runs):
        _ = session.run(None, {input_name: dummy_np})
    return ((time.perf_counter() - start) * 1000.0) / max(1, runs)


def _collect_calibration_samples(
    cfg: Dict[str, Any],
    img_size: int,
    calibration_dir: Optional[Path | str] = None,
    num_samples: int = 24,
) -> List[np.ndarray]:
    """Load real leaf images for INT8 calibration, or fall back to ImageNet-range synthetic samples."""
    samples: List[np.ndarray] = []
    if calibration_dir is not None:
        cal_path = Path(calibration_dir)
        tf = get_transforms(
            img_size=img_size,
            mean=tuple(cfg["data"]["imagenet_mean"]),
            std=tuple(cfg["data"]["imagenet_std"]),
            is_train=False,
        )
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for img_file in sorted(cal_path.rglob("*")):
            if img_file.suffix.lower() not in exts:
                continue
            bgr = cv2.imread(str(img_file))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            tensor = tf(Image.fromarray(rgb)).unsqueeze(0).numpy().astype(np.float32)
            samples.append(tensor)
            if len(samples) >= num_samples:
                break

    if not samples:
        rng = np.random.default_rng(cfg["project"]["seed"])
        for _ in range(num_samples):
            sample = rng.normal(loc=0.0, scale=1.0, size=(1, 3, img_size, img_size)).astype(
                np.float32
            )
            samples.append(sample)

    return samples


def export_checkpoint_to_onnx(
    checkpoint_path: Path | str,
    cfg: Dict[str, Any],
    output_path: Optional[Path | str] = None,
    opset_version: int = 17,
    parity_atol: float = 1e-4,
    latency_runs: int = 20,
) -> Dict[str, Any]:
    """Export a saved PyTorch checkpoint to FP32 ONNX and verify numerical parity."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_name: str = ckpt["model_name"]
    num_classes: int = int(ckpt["num_classes"])
    img_size: int = int(ckpt.get("img_size", cfg["data"]["img_size"]))
    class_to_idx: Dict[str, int] = ckpt["class_to_idx"]

    model = build_model(
        model_name=model_name,
        cfg=cfg,
        num_classes=num_classes,
        pretrained=False,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    if output_path is not None:
        onnx_path = Path(output_path)
    else:
        exports_dir = PROJECT_ROOT / cfg["artifacts"]["exports_dir"]
        onnx_path = exports_dir / f"{model_name}.onnx"
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    export_kwargs: Dict[str, Any] = {
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    }
    # Use classic TorchScript ONNX exporter on PyTorch 2.5+ so onnxscript is not required
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, dummy_input, str(onnx_path), **export_kwargs)

    # Structural validation
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Numerical parity check against PyTorch
    with torch.no_grad():
        pt_logits = model(dummy_input).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_logits = session.run(None, {input_name: dummy_input.numpy()})[0]

    max_abs_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    if max_abs_diff >= parity_atol:
        raise RuntimeError(
            f"ONNX parity check failed for {model_name}: max_abs_diff={max_abs_diff:.6f} >= {parity_atol}"
        )

    cpu_latency_ms = _measure_ort_latency_ms(session, dummy_input.numpy(), runs=latency_runs)
    size_mb = onnx_path.stat().st_size / (1024 * 1024)

    # Save sidecar metadata JSON for FastAPI serving
    meta_path = onnx_path.with_name(f"{onnx_path.stem}_meta.json")
    meta = {
        "model_name": model_name,
        "num_classes": num_classes,
        "img_size": img_size,
        "imagenet_mean": cfg["data"]["imagenet_mean"],
        "imagenet_std": cfg["data"]["imagenet_std"],
        "class_to_idx": class_to_idx,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    result = {
        "model_name": model_name,
        "onnx_path": str(onnx_path),
        "meta_path": str(meta_path),
        "max_abs_diff": max_abs_diff,
        "size_mb": round(size_mb, 2),
        "cpu_latency_ms": round(cpu_latency_ms, 2),
    }
    print(
        f"[ONNX FP32] {model_name:<12} | max_diff: {max_abs_diff:.2e} | "
        f"size: {result['size_mb']:.2f} MB | CPU: {result['cpu_latency_ms']:.2f} ms"
    )
    return result


def quantize_onnx_static_int8(
    fp32_onnx_path: Path | str,
    cfg: Dict[str, Any],
    int8_onnx_path: Optional[Path | str] = None,
    calibration_dir: Optional[Path | str] = None,
    num_calibration_samples: int = 24,
    latency_runs: int = 20,
) -> Dict[str, Any]:
    """Apply static QDQ INT8 quantization to an FP32 ONNX model and benchmark size/latency."""
    fp32_path = Path(fp32_onnx_path)
    if not fp32_path.exists():
        raise FileNotFoundError(f"FP32 ONNX file not found: {fp32_path}")

    out_path = (
        Path(int8_onnx_path)
        if int8_onnx_path is not None
        else fp32_path.with_name(f"{fp32_path.stem}_int8.onnx")
    )
    prep_path = fp32_path.with_name(f"{fp32_path.stem}_prep.onnx")

    # Run ORT graph pre-processing for cleaner INT8 fusion (fallback gracefully if skipped)
    model_to_quantize = fp32_path
    try:
        quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)
        model_to_quantize = prep_path
    except Exception:
        model_to_quantize = fp32_path

    img_size = int(cfg["data"]["img_size"])
    fp32_sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    input_name = fp32_sess.get_inputs()[0].name
    samples = _collect_calibration_samples(
        cfg=cfg,
        img_size=img_size,
        calibration_dir=calibration_dir,
        num_samples=num_calibration_samples,
    )
    reader = ImageCalibrationDataReader(input_name=input_name, samples=samples)

    try:
        quantize_static(
            model_input=str(model_to_quantize),
            model_output=str(out_path),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=False,
        )
    finally:
        if prep_path.exists():
            prep_path.unlink()

    dummy_np = samples[0]
    fp32_ms = _measure_ort_latency_ms(fp32_sess, dummy_np, runs=latency_runs)
    int8_sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    int8_ms = _measure_ort_latency_ms(int8_sess, dummy_np, runs=latency_runs)
    int8_out = int8_sess.run(None, {input_name: dummy_np})[0]

    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = out_path.stat().st_size / (1024 * 1024)
    compression_x = fp32_mb / max(int8_mb, 1e-6)

    summary = {
        "int8_onnx_path": str(out_path),
        "output_shape": list(int8_out.shape),
        "fp32_size_mb": round(fp32_mb, 2),
        "int8_size_mb": round(int8_mb, 2),
        "compression_ratio": round(compression_x, 2),
        "fp32_cpu_ms": round(fp32_ms, 2),
        "int8_cpu_ms": round(int8_ms, 2),
    }
    print(
        f"[ONNX INT8] Size: {summary['fp32_size_mb']:.2f} MB -> {summary['int8_size_mb']:.2f} MB "
        f"({summary['compression_ratio']:.2f}x smaller) | "
        f"CPU: {summary['fp32_cpu_ms']:.2f} ms -> {summary['int8_cpu_ms']:.2f} ms"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export AgriScan AI checkpoint to ONNX (+ optional INT8).")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained .pt checkpoint.")
    parser.add_argument("--output", type=str, default=None, help="Override output .onnx path.")
    parser.add_argument("--quantize-int8", action="store_true", help="Also produce static INT8 ONNX.")
    parser.add_argument("--calibration-dir", type=str, default=None, help="Folder of leaf images for INT8 calibration.")
    args = parser.parse_args()

    cfg = load_config()
    fp32_res = export_checkpoint_to_onnx(
        checkpoint_path=args.checkpoint,
        cfg=cfg,
        output_path=args.output,
    )
    if args.quantize_int8:
        quantize_onnx_static_int8(
            fp32_onnx_path=fp32_res["onnx_path"],
            cfg=cfg,
            calibration_dir=args.calibration_dir,
        )


if __name__ == "__main__":
    main()