"""Streamlit web page for uploading leaf photos and showing diagnosis, heatmaps, and remedies."""

import base64
from io import BytesIO
from typing import Any, Dict, Optional

from PIL import Image
import requests
import streamlit as st


DEFAULT_API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="AgriScan AI — Plant Disease Diagnostics",
    page_icon="🌿",
    layout="wide",
)


def fetch_health(api_url: str) -> Optional[Dict[str, Any]]:
    """Query FastAPI /health endpoint to verify backend status and loaded model."""
    try:
        resp = requests.get(f"{api_url.rstrip('/')}/health", timeout=4)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def decode_b64_image(b64_str: str) -> Image.Image:
    raw = base64.b64decode(b64_str)
    return Image.open(BytesIO(raw))


def severity_badge_html(severity: str) -> str:
    colors = {
        "None (Healthy)": ("#1b5e20", "#e8f5e9"),
        "Low": ("#0d47a1", "#e3f2fd"),
        "Moderate": ("#e65100", "#fff3e0"),
        "High": ("#b71c1c", "#ffebee"),
    }
    fg, bg = colors.get(severity, ("#37474f", "#eceff1"))
    return (
        f"<span style='background-color:{bg}; color:{fg}; padding:4px 12px; "
        f"border-radius:14px; font-weight:700; font-size:0.95rem;'>"
        f"Severity: {severity}</span>"
    )


def main() -> None:
    # Sidebar: Backend Connection & Controls
    with st.sidebar:
        st.title("AgriScan AI")
        st.caption("Explainable CNN Crop Diagnostics")
        st.divider()

        api_url = st.text_input("FastAPI Server URL", value=DEFAULT_API_URL)
        health = fetch_health(api_url)

        if health is None:
            st.error("Backend offline. Start FastAPI with:\n`uvicorn backend.main:app --reload`")
            strict_ood = True
        else:
            st.success("Backend Connected")
            st.markdown(f"**Model:** `{health['model_name']}`")
            st.markdown(f"**Classes:** `{health['num_classes']}`")
            st.markdown(f"**ONNX Runtime:** `{'Enabled' if health['onnx_enabled'] else 'PyTorch Only'}`")
            st.markdown(f"**Device:** `{health['device']}`")

            demo_mode = bool(health.get("demo_mode", False))
            if demo_mode:
                st.warning(
                    "Running in **Demo Mode** (untrained weights). "
                    "Drop Kaggle-trained `.pt` checkpoints into `artifacts/checkpoints/` for live accuracy."
                )

            strict_ood = st.checkbox(
                "Enforce Post-Inference Confidence OOD Gate",
                value=not demo_mode,
                help=(
                    "Rejects low-confidence or high-entropy predictions. "
                    "Unchecked automatically in Demo Mode so you can preview Grad-CAM and Remedies."
                ),
            )

        st.divider()
        st.markdown(
            "**4-Step Workflow**\n"
            "1. **Capture** — Upload or snap a leaf photo\n"
            "2. **Classify** — 38 crop-disease classes\n"
            "3. **Explain** — Grad-CAM lesion heatmap\n"
            "4. **Treat** — Severity tier & remedy plan"
        )

    # Main Header
    st.title("AgriScan AI — Explainable Plant Disease Detection")
    st.write(
        "Upload or capture a clear crop leaf photo to run the **OOD Safety Gate**, "
        "**CNN Diagnosis**, **Grad-CAM Lesion Heatmap**, and **Field Remedy Lookup**."
    )

    # Step 1: Capture (Upload or Camera)
    tab_upload, tab_camera = st.tabs(["Upload Leaf Photo", "Capture with Camera"])
    uploaded_file = None

    with tab_upload:
        file_up = st.file_uploader(
            "Choose a leaf image (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if file_up is not None:
            uploaded_file = file_up

    with tab_camera:
        cam_photo = st.camera_input("Take a focused photo of the diseased leaf")
        if cam_photo is not None:
            uploaded_file = cam_photo

    if uploaded_file is None:
        st.info("Upload a crop leaf image above to begin real-time diagnosis.")
        return

    preview_col, action_col = st.columns([1, 2])
    with preview_col:
        st.image(uploaded_file, caption="Captured Input Leaf", width=300)

    with action_col:
        st.subheader("Ready for Diagnostics")
        st.write(
            "Clicking **Run AgriScan Diagnosis** executes:\n"
            "- OpenCV sharpness & foliage OOD safety gate\n"
            "- 224×224 RGB ImageNet-normalized CNN classification\n"
            "- Final-layer Grad-CAM heatmap overlay\n"
            "- SQLite organic, chemical & prevention protocol lookup"
        )
        run_btn = st.button("Run AgriScan Diagnosis", type="primary")

    if not run_btn:
        return

    if health is None:
        st.error("Cannot run diagnosis because the FastAPI server is not reachable.")
        return

    with st.spinner("Running OOD Safety Gate, CNN Inference, and Grad-CAM..."):
        try:
            response = requests.post(
                f"{api_url.rstrip('/')}/predict",
                params={"strict_ood": str(strict_ood).lower()},
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type or "image/jpeg",
                    )
                },
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as exc:
            st.error(f"API request failed: {exc}")
            return

    st.divider()

    # Handle OOD Safety Gate Rejection
    if data.get("status") == "rejected":
        gate = data["ood_gate"]
        st.error(f"OOD Safety Gate Triggered ({gate['stage']}): {gate['reason']}")
        st.caption(f"Gate Diagnostics: {gate.get('metrics', {})} | Latency: {data.get('latency_ms')} ms")
        return

    # Step 2: Classify Results
    pred = data["prediction"]
    xai = data["explainability"]
    remedy = data["remedy"]
    gate = data["ood_gate"]

    if data.get("demo_mode"):
        st.info(
            "Demo Mode Active: Predictions below come from untrained local weights. "
            "Train on Kaggle T4 GPU and place checkpoints in `artifacts/checkpoints/` for production accuracy."
        )

    st.subheader(f"Diagnosis: {pred['crop']} — {pred['disease']}")
    st.markdown(severity_badge_html(pred["severity_tier"]), unsafe_allow_html=True)
    st.write("")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Confidence", f"{pred['confidence'] * 100:.1f}%")
    m2.metric("Lesion Focus Area", f"{pred['lesion_focus_ratio'] * 100:.1f}%")
    m3.metric("End-to-End Latency", f"{data['latency_ms']:.1f} ms")
    m4.metric("Backend", data.get("inference_backend", "pytorch"))

    st.progress(min(max(float(pred["confidence"]), 0.0), 1.0))

    # Step 3: Explain (Side-by-Side Original + Grad-CAM)
    st.divider()
    st.subheader("Grad-CAM Visual Explainability")
    col_orig, col_cam, col_top3 = st.columns([1, 1, 1])

    with col_orig:
        st.image(
            decode_b64_image(xai["original_png_base64"]),
            caption="Preprocessed Leaf (224×224 RGB)",
            width=300,
        )

    with col_cam:
        st.image(
            decode_b64_image(xai["heatmap_png_base64"]),
            caption="Grad-CAM Lesion Activation Overlay",
            width=300,
        )

    with col_top3:
        st.markdown("**Top-3 Candidate Classes**")
        for rank, item in enumerate(pred["top_3"], start=1):
            st.markdown(
                f"{rank}. **{item['crop']} — {item['disease']}** "
                f"(`{item['confidence'] * 100:.1f}%`)"
            )
        st.markdown("**OOD Gate Metrics**")
        st.json(gate.get("metrics", {}))

    # Step 4: Treat (Remedy Card)
    st.divider()
    st.subheader("Actionable Field Remedy Plan")
    t_org, t_chem, t_prev = st.tabs(
        ["Organic Care", "Chemical Treatment", "Prevention & Field Hygiene"]
    )
    with t_org:
        st.success(remedy["organic"])
    with t_chem:
        st.warning(remedy["chemical"])
    with t_prev:
        st.info(remedy["prevention"])


if __name__ == "__main__":
    main()