import base64
from pathlib import Path
import socket
import tempfile
import threading
import time

import cv2
import numpy as np
import requests
import torch
import uvicorn

from backend.db import CANONICAL_CLASSES, get_remedy, init_db, list_all_remedies
from backend.main import create_app
from configs.settings import load_config, seed_everything
from export.export_onnx import export_checkpoint_to_onnx
from models.transfer_models import build_model


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_synthetic_leaf_jpg() -> bytes:
    """Create a sharp synthetic diseased green leaf JPEG byte payload."""
    img = np.full((224, 224, 3), (35, 40, 35), dtype=np.uint8)
    cv2.ellipse(img, (112, 112), (82, 56), -20, 0, 360, (35, 165, 55), -1)
    cv2.line(img, (40, 138), (184, 86), (60, 200, 90), 2)
    for center, radius in [((88, 105), 14), ((135, 120), 11), ((118, 92), 9)]:
        cv2.circle(img, center, radius + 4, (40, 190, 195), -1)
        cv2.circle(img, center, radius, (25, 45, 75), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _make_blurry_jpg() -> bytes:
    leaf_arr = np.frombuffer(_make_synthetic_leaf_jpg(), dtype=np.uint8)
    leaf = cv2.imdecode(leaf_arr, cv2.IMREAD_COLOR)
    blur = cv2.GaussianBlur(leaf, (31, 31), 0)
    ok, buf = cv2.imencode(".jpg", blur)
    assert ok
    return buf.tobytes()


def _make_non_leaf_jpg() -> bytes:
    board = np.zeros((224, 224, 3), dtype=np.uint8)
    for y in range(0, 224, 16):
        for x in range(0, 224, 16):
            color = (220, 80, 40) if ((x // 16 + y // 16) % 2 == 0) else (235, 235, 240)
            board[y : y + 16, x : x + 16] = color
    ok, buf = cv2.imencode(".jpg", board)
    assert ok
    return buf.tobytes()


def _save_confident_test_checkpoint(cfg: dict, ckpt_path: Path, target_class_name: str) -> None:
    """Create a Custom CNN checkpoint biased to confidently predict target_class_name for API testing."""
    class_to_idx = {name: i for i, name in enumerate(CANONICAL_CLASSES)}
    target_idx = class_to_idx[target_class_name]

    model = build_model("custom", cfg, num_classes=len(CANONICAL_CLASSES), pretrained=False)
    with torch.no_grad():
        model.fc.bias.fill_(-2.5)
        model.fc.bias[target_idx] = 6.5

    payload = {
        "model_name": "custom",
        "num_classes": len(CANONICAL_CLASSES),
        "img_size": cfg["data"]["img_size"],
        "class_to_idx": class_to_idx,
        "state_dict": model.state_dict(),
    }
    torch.save(payload, ckpt_path)


def main() -> None:
    print("=== Phase 7 SQLite Remedy DB & FastAPI Backend Verification ===")
    cfg = load_config()
    seed_everything(cfg["project"]["seed"])

    # 1. Verify production SQLite DB creation & all 38 PlantVillage classes
    prod_db = init_db()
    all_records = list_all_remedies(prod_db)
    assert len(all_records) == 38, f"Expected 38 remedy classes, got {len(all_records)}"
    sample_remedy = get_remedy("Tomato___Late_blight", db_path=prod_db)
    assert sample_remedy["crop"] == "Tomato" and sample_remedy["disease"] == "Late Blight"
    print(f"[PASS] SQLite Remedy DB initialized with all {len(all_records)} PlantVillage classes.")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt_path = tmp_path / "custom_best.pt"
        onnx_path = tmp_path / "custom.onnx"

        _save_confident_test_checkpoint(cfg, ckpt_path, target_class_name="Tomato___Early_blight")
        export_checkpoint_to_onnx(ckpt_path, cfg, output_path=onnx_path, latency_runs=5)

        test_app = create_app(
            checkpoint_path=ckpt_path,
            onnx_path=onnx_path,
            db_path=prod_db,
        )

        port = _find_free_port()
        base_url = f"http://127.0.0.1:{port}"
        uv_cfg = uvicorn.Config(test_app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(uv_cfg)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        # Wait for uvicorn server startup
        for _ in range(50):
            if server.started:
                break
            time.sleep(0.1)
        assert server.started, "Uvicorn test server failed to start."

        try:
            # 2. Test GET /health
            r_health = requests.get(f"{base_url}/health", timeout=10)
            assert r_health.status_code == 200
            h_json = r_health.json()
            assert h_json["status"] == "healthy"
            assert h_json["onnx_enabled"] is True
            assert h_json["num_classes"] == 38
            print(f"[PASS] GET /health  | model: {h_json['model_name']} | onnx: {h_json['onnx_enabled']}")

            # 3. Test GET /classes
            r_cls = requests.get(f"{base_url}/classes", timeout=10)
            assert r_cls.status_code == 200
            assert r_cls.json()["count"] == 38
            print("[PASS] GET /classes | returned 38 crop-disease remedies.")

            # 4. Test POST /predict with blurry image -> OOD Rejection
            r_blur = requests.post(
                f"{base_url}/predict",
                files={"file": ("blur.jpg", _make_blurry_jpg(), "image/jpeg")},
                timeout=15,
            )
            assert r_blur.status_code == 200
            b_json = r_blur.json()
            assert b_json["status"] == "rejected"
            assert b_json["ood_gate"]["stage"] == "image_quality"
            print(f"[PASS] POST /predict (blurry)   -> rejected ({b_json['ood_gate']['stage']})")

            # 5. Test POST /predict with non-leaf image -> OOD Rejection
            r_non = requests.post(
                f"{base_url}/predict",
                files={"file": ("checker.jpg", _make_non_leaf_jpg(), "image/jpeg")},
                timeout=15,
            )
            assert r_non.status_code == 200
            n_json = r_non.json()
            assert n_json["status"] == "rejected"
            print(f"[PASS] POST /predict (non-leaf) -> rejected ({n_json['ood_gate']['stage']})")

            # 6. Test POST /predict with valid diseased leaf -> Full ONNX + Grad-CAM + Remedy JSON
            r_ok = requests.post(
                f"{base_url}/predict",
                files={"file": ("leaf.jpg", _make_synthetic_leaf_jpg(), "image/jpeg")},
                timeout=20,
            )
            assert r_ok.status_code == 200
            p_json = r_ok.json()
            assert p_json["status"] == "ok"
            assert p_json["inference_backend"] == "onnxruntime+pytorch_xai"
            assert p_json["prediction"]["class_key"] == "Tomato___Early_blight"
            assert p_json["prediction"]["confidence"] > 0.80
            assert p_json["prediction"]["severity_tier"] in {"Low", "Moderate", "High"}
            assert len(p_json["prediction"]["top_3"]) == 3
            assert len(base64.b64decode(p_json["explainability"]["heatmap_png_base64"])) > 1000
            assert "copper" in p_json["remedy"]["organic"].lower()
            print(
                f"[PASS] POST /predict (leaf)     -> {p_json['prediction']['crop']} / "
                f"{p_json['prediction']['disease']} ({p_json['prediction']['confidence']*100:.1f}%) | "
                f"severity: {p_json['prediction']['severity_tier']} | "
                f"backend: {p_json['inference_backend']} | {p_json['latency_ms']} ms"
            )
        finally:
            server.should_exit = True
            thread.join(timeout=5)

    print("\nPhase 7 COMPLETE. Ready for Phase 8.")


if __name__ == "__main__":
    main()