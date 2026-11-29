"""Convert ONNX models to small full-INT8 TensorFlow Lite models for mobile or edge devices."""

import argparse
import importlib
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

from configs.settings import load_config


def is_tflite_toolchain_available() -> Tuple[bool, str]:
    """Check whether optional TensorFlow + onnx2tf packages are installed."""
    missing = []
    for pkg in ("tensorflow", "onnx2tf"):
        try:
            importlib.import_module(pkg)
        except ImportError:
            missing.append(pkg)

    if missing:
        return (
            False,
            f"Optional TFLite toolchain missing ({', '.join(missing)}). "
            "Install on Kaggle/Colab or locally with: pip install tensorflow onnx2tf",
        )
    return True, "TFLite toolchain ready."


def _load_nhwc_calibration_samples(
    cfg: Dict[str, Any],
    img_size: int,
    calibration_dir: Optional[Path | str] = None,
    num_samples: int = 32,
) -> List[np.ndarray]:
    """Prepare NHWC (1, H, W, 3) ImageNet-normalized float32 samples for TFLite INT8 calibration."""
    mean = np.array(cfg["data"]["imagenet_mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.array(cfg["data"]["imagenet_std"], dtype=np.float32).reshape(1, 1, 3)
    samples: List[np.ndarray] = []

    if calibration_dir is not None:
        cal_path = Path(calibration_dir)
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for img_file in sorted(cal_path.rglob("*")):
            if img_file.suffix.lower() not in exts:
                continue
            bgr = cv2.imread(str(img_file))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
            norm = ((resized.astype(np.float32) / 255.0) - mean) / std
            samples.append(np.expand_dims(norm, axis=0))
            if len(samples) >= num_samples:
                break

    if not samples:
        rng = np.random.default_rng(cfg["project"]["seed"])
        for _ in range(num_samples):
            arr = rng.normal(loc=0.0, scale=1.0, size=(1, img_size, img_size, 3)).astype(np.float32)
            samples.append(arr)

    return samples


def benchmark_tflite_model(
    tflite_path: Path | str,
    warmup: int = 5,
    runs: int = 20,
) -> Dict[str, Any]:
    """Run TFLite Interpreter inference on CPU and report size (MB) and latency (ms)."""
    import tensorflow as tf

    path = Path(tflite_path)
    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    in_shape = tuple(int(x) for x in input_details["shape"])
    in_dtype = input_details["dtype"]
    if np.issubdtype(in_dtype, np.integer):
        dummy = np.zeros(in_shape, dtype=in_dtype)
    else:
        dummy = np.zeros(in_shape, dtype=np.float32)

    for _ in range(warmup):
        interpreter.set_tensor(input_details["index"], dummy)
        interpreter.invoke()

    start = time.perf_counter()
    for _ in range(runs):
        interpreter.set_tensor(input_details["index"], dummy)
        interpreter.invoke()
    latency_ms = ((time.perf_counter() - start) * 1000.0) / max(1, runs)

    output = interpreter.get_tensor(output_details["index"])
    return {
        "tflite_path": str(path),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "cpu_latency_ms": round(latency_ms, 2),
        "input_dtype": str(in_dtype),
        "output_shape": list(output.shape),
    }


def export_onnx_to_tflite_int8(
    fp32_onnx_path: Path | str,
    cfg: Dict[str, Any],
    output_tflite_path: Optional[Path | str] = None,
    calibration_dir: Optional[Path | str] = None,
    num_calibration_samples: int = 32,
) -> Dict[str, Any]:
    """Convert FP32 ONNX -> TF SavedModel (NHWC) -> full INT8 TFLite model."""
    available, message = is_tflite_toolchain_available()
    if not available:
        raise RuntimeError(message)

    import onnx2tf
    import tensorflow as tf

    onnx_path = Path(fp32_onnx_path)
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    out_path = (
        Path(output_tflite_path)
        if output_tflite_path is not None
        else onnx_path.with_name(f"{onnx_path.stem}_int8.tflite")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img_size = int(cfg["data"]["img_size"])
    samples = _load_nhwc_calibration_samples(
        cfg=cfg,
        img_size=img_size,
        calibration_dir=calibration_dir,
        num_samples=num_calibration_samples,
    )

    def representative_dataset_gen() -> Generator[List[np.ndarray], None, None]:
        for sample in samples:
            yield [sample]

    with tempfile.TemporaryDirectory() as tmp_dir:
        saved_model_dir = Path(tmp_dir) / "saved_model"
        onnx2tf.convert(
            input_onnx_file_path=str(onnx_path),
            output_folder_path=str(saved_model_dir),
            non_verbose=True,
        )

        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset_gen
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        tflite_bytes = converter.convert()

    out_path.write_bytes(tflite_bytes)
    bench = benchmark_tflite_model(out_path)
    fp32_mb = onnx_path.stat().st_size / (1024 * 1024)
    bench["fp32_onnx_mb"] = round(fp32_mb, 2)
    bench["compression_ratio"] = round(fp32_mb / max(bench["size_mb"], 1e-6), 2)

    print(
        f"[TFLite INT8] {onnx_path.name} ({bench['fp32_onnx_mb']:.2f} MB) -> "
        f"{out_path.name} ({bench['size_mb']:.2f} MB, {bench['compression_ratio']:.2f}x smaller) | "
        f"CPU: {bench['cpu_latency_ms']:.2f} ms"
    )
    return bench


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert FP32 ONNX model to INT8 TFLite.")
    parser.add_argument("--onnx", type=str, required=True, help="Path to FP32 .onnx model.")
    parser.add_argument("--output", type=str, default=None, help="Override output .tflite path.")
    parser.add_argument("--calibration-dir", type=str, default=None, help="Leaf image directory for INT8 calibration.")
    args = parser.parse_args()

    cfg = load_config()
    export_onnx_to_tflite_int8(
        fp32_onnx_path=args.onnx,
        cfg=cfg,
        output_tflite_path=args.output,
        calibration_dir=args.calibration_dir,
    )


if __name__ == "__main__":
    main()