"""FastAPI server that connects image uploads to prediction, XAI, OOD, and remedy services."""

import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import onnxruntime as ort
from PIL import Image
import torch

from backend.db import (
    CANONICAL_CLASSES,
    compute_severity_tier,
    get_remedy,
    init_db,
    list_all_remedies,
)
from configs.settings import PROJECT_ROOT, get_device, load_config
from data.dataset import get_transforms
from models.transfer_models import build_model
from xai.gradcam import GradCAM, encode_rgb_to_base64_png
from xai.ood_gate import check_image_quality, check_prediction_ood


class AgriScanInferenceService:
    """End-to-end runtime engine: OpenCV -> OOD Gate -> ONNX/PyTorch -> Grad-CAM -> SQLite."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        checkpoint_path: Optional[Path | str] = None,
        onnx_path: Optional[Path | str] = None,
        db_path: Optional[Path | str] = None,
    ) -> None:
        self.cfg = cfg
        self.device = get_device()
        self.db_path = init_db(db_path)

        self.img_size: int = int(cfg["data"]["img_size"])
        self.transform = get_transforms(
            img_size=self.img_size,
            mean=tuple(cfg["data"]["imagenet_mean"]),
            std=tuple(cfg["data"]["imagenet_std"]),
            is_train=False,
        )

        self.onnx_session: Optional[ort.InferenceSession] = None
        self.demo_mode: bool = False
        self.model_name: str = "mobilenet"
        self.idx_to_class: Dict[int, str] = {}

        resolved_ckpt = self._resolve_checkpoint(checkpoint_path)
        if resolved_ckpt is not None:
            ckpt = torch.load(resolved_ckpt, map_location=self.device, weights_only=False)
            self.model_name = str(ckpt["model_name"])
            num_classes = int(ckpt["num_classes"])
            self.img_size = int(ckpt.get("img_size", self.img_size))
            class_to_idx: Dict[str, int] = ckpt["class_to_idx"]
            self.idx_to_class = {int(idx): name for name, idx in class_to_idx.items()}

            self.model = build_model(
                model_name=self.model_name,
                cfg=cfg,
                num_classes=num_classes,
                pretrained=False,
            )
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.to(self.device).eval()

            resolved_onnx = self._resolve_onnx(onnx_path, self.model_name)
            if resolved_onnx is not None:
                self.onnx_session = ort.InferenceSession(
                    str(resolved_onnx),
                    providers=["CPUExecutionProvider"],
                )
        else:
            # No trained checkpoint yet: boot cleanly in demo mode for local API/UI testing
            self.demo_mode = True
            self.model_name = "mobilenet (demo-untrained)"
            self.idx_to_class = {i: name for i, name in enumerate(CANONICAL_CLASSES)}
            self.model = build_model(
                model_name="mobilenet",
                cfg=cfg,
                num_classes=len(CANONICAL_CLASSES),
                pretrained=False,
            ).to(self.device)
            self.model.eval()

        self.gradcam = GradCAM(self.model)

    def _resolve_checkpoint(self, explicit_path: Optional[Path | str]) -> Optional[Path]:
        if explicit_path is not None:
            p = Path(explicit_path)
            if not p.exists():
                raise FileNotFoundError(f"Checkpoint not found: {p}")
            return p

        env_ckpt = os.getenv("AGRISCAN_CHECKPOINT")
        if env_ckpt:
            p = Path(env_ckpt)
            if p.exists():
                return p

        ckpt_dir = PROJECT_ROOT / self.cfg["artifacts"]["checkpoints_dir"]
        for candidate in ("mobilenet_best.pt", "efficientnet_best.pt", "custom_best.pt"):
            p = ckpt_dir / candidate
            if p.exists():
                return p
        return None

    def _resolve_onnx(
        self,
        explicit_onnx: Optional[Path | str],
        model_name: str,
    ) -> Optional[Path]:
        if explicit_onnx is not None:
            p = Path(explicit_onnx)
            return p if p.exists() else None

        exports_dir = PROJECT_ROOT / self.cfg["artifacts"]["exports_dir"]
        candidate = exports_dir / f"{model_name}.onnx"
        return candidate if candidate.exists() else None

    def _predict_logits(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Run fast ONNX Runtime inference if exported, otherwise PyTorch forward pass."""
        if self.onnx_session is not None:
            input_name = self.onnx_session.get_inputs()[0].name
            ort_in = input_tensor.unsqueeze(0).cpu().numpy().astype(np.float32)
            ort_out = self.onnx_session.run(None, {input_name: ort_in})[0]
            return torch.from_numpy(ort_out)

        with torch.no_grad():
            return self.model(input_tensor.unsqueeze(0).to(self.device)).cpu()

    def predict_image_bytes(
        self,
        image_bytes: bytes,
        strict_ood: bool = True,
    ) -> Dict[str, Any]:
        """Execute full diagnostic workflow on uploaded image bytes."""
        start_t = time.perf_counter()

        # 1. Decode image with OpenCV
        buf = np.frombuffer(image_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Unable to decode uploaded image. Upload a valid JPG or PNG photo.")

        # 2. Pre-inference OOD Safety Gate (blur & foliage check)
        quality_gate = check_image_quality(img_bgr, self.cfg)
        if not quality_gate.passed:
            return {
                "status": "rejected",
                "demo_mode": self.demo_mode,
                "ood_gate": {
                    "passed": False,
                    "stage": quality_gate.stage,
                    "reason": quality_gate.reason,
                    "metrics": quality_gate.metrics,
                },
                "latency_ms": round((time.perf_counter() - start_t) * 1000.0, 2),
            }

        # 3. Preprocess (224x224 RGB + ImageNet normalization)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        orig_rgb_224 = cv2.resize(img_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        input_tensor = self.transform(Image.fromarray(img_rgb))

        # 4. Primary inference (ONNX Runtime when available, else PyTorch)
        logits = self._predict_logits(input_tensor)
        pred_gate = check_prediction_ood(logits, self.cfg)
        combined_metrics = {**quality_gate.metrics, **pred_gate.metrics}

        if strict_ood and not pred_gate.passed:
            return {
                "status": "rejected",
                "demo_mode": self.demo_mode,
                "ood_gate": {
                    "passed": False,
                    "stage": pred_gate.stage,
                    "reason": pred_gate.reason,
                    "metrics": combined_metrics,
                },
                "latency_ms": round((time.perf_counter() - start_t) * 1000.0, 2),
            }

        # 5. Extract top-3 predictions
        probs = torch.softmax(logits[0].float(), dim=-1)
        k = min(3, probs.numel())
        top_probs, top_indices = torch.topk(probs, k=k)
        top_predictions: List[Dict[str, Any]] = []
        for prob_val, idx_val in zip(top_probs.tolist(), top_indices.tolist()):
            cls_key = self.idx_to_class.get(int(idx_val), f"class_{idx_val}")
            rem = get_remedy(cls_key, db_path=self.db_path)
            top_predictions.append(
                {
                    "class_key": cls_key,
                    "crop": rem["crop"],
                    "disease": rem["disease"],
                    "confidence": round(float(prob_val), 4),
                }
            )

        best_idx = int(top_indices[0].item())
        best_class_key = self.idx_to_class.get(best_idx, f"class_{best_idx}")
        best_conf = float(top_probs[0].item())

        # 6. Generate Grad-CAM lesion heatmap overlay
        cam_out = self.gradcam.generate(
            input_tensor=input_tensor,
            orig_rgb=orig_rgb_224,
            target_class=best_idx,
            alpha=float(self.cfg["xai"]["heatmap_alpha"]),
        )
        lesion_area_ratio = float((cam_out.heatmap >= 0.5).mean())
        heatmap_b64 = encode_rgb_to_base64_png(cam_out.overlay_rgb)
        original_b64 = encode_rgb_to_base64_png(orig_rgb_224)

        # 7. Query SQLite Remedy Knowledge Base + compute severity tier
        remedy = get_remedy(best_class_key, db_path=self.db_path)
        severity_tier = compute_severity_tier(
            base_severity=remedy["base_severity"],
            is_healthy=remedy["is_healthy"],
            lesion_area_ratio=lesion_area_ratio,
        )

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        return {
            "status": "ok",
            "demo_mode": self.demo_mode,
            "inference_backend": "onnxruntime+pytorch_xai" if self.onnx_session else "pytorch",
            "model_name": self.model_name,
            "latency_ms": round(elapsed_ms, 2),
            "ood_gate": {
                "passed": pred_gate.passed,
                "stage": "all_passed" if pred_gate.passed else "bypassed_demo",
                "reason": pred_gate.reason,
                "metrics": combined_metrics,
            },
            "prediction": {
                "class_idx": best_idx,
                "class_key": best_class_key,
                "crop": remedy["crop"],
                "disease": remedy["disease"],
                "is_healthy": remedy["is_healthy"],
                "confidence": round(best_conf, 4),
                "severity_tier": severity_tier,
                "lesion_focus_ratio": round(lesion_area_ratio, 4),
                "top_3": top_predictions,
            },
            "explainability": {
                "method": "Grad-CAM",
                "original_png_base64": original_b64,
                "heatmap_png_base64": heatmap_b64,
            },
            "remedy": {
                "organic": remedy["organic_remedy"],
                "chemical": remedy["chemical_remedy"],
                "prevention": remedy["prevention_tips"],
            },
        }


def create_app(
    checkpoint_path: Optional[Path | str] = None,
    onnx_path: Optional[Path | str] = None,
    db_path: Optional[Path | str] = None,
) -> FastAPI:
    """FastAPI application factory."""
    cfg = load_config()
    service = AgriScanInferenceService(
        cfg=cfg,
        checkpoint_path=checkpoint_path,
        onnx_path=onnx_path,
        db_path=db_path,
    )

    application = FastAPI(
        title="AgriScan AI API",
        description="Explainable CNN Plant Disease Diagnostics with OOD Gate, Grad-CAM, and Remedies.",
        version="1.0.0",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.state.service = service

    @application.get("/health")
    def health() -> Dict[str, Any]:
        svc: AgriScanInferenceService = application.state.service
        return {
            "status": "healthy",
            "project": cfg["project"]["name"],
            "model_name": svc.model_name,
            "demo_mode": svc.demo_mode,
            "onnx_enabled": svc.onnx_session is not None,
            "num_classes": len(svc.idx_to_class),
            "device": str(svc.device),
        }

    @application.get("/classes")
    def classes() -> Dict[str, Any]:
        svc: AgriScanInferenceService = application.state.service
        records = list_all_remedies(svc.db_path)
        return {"count": len(records), "classes": records}

    @application.post("/predict")
    async def predict(
        file: UploadFile = File(...),
        strict_ood: bool = Query(
            default=True,
            description="Reject low-confidence/high-entropy predictions via the OOD safety gate.",
        ),
    ) -> Dict[str, Any]:
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        svc: AgriScanInferenceService = application.state.service
        try:
            return svc.predict_image_bytes(image_bytes=image_bytes, strict_ood=strict_ood)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return application


app = create_app()