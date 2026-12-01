from __future__ import annotations

import os
import hashlib
import io
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch


APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR / "src"))
from lidc_inference import (  # noqa: E402
    INPUT_SHAPE,
    OPERATING_THRESHOLD,
    MultiWindowResidual3DCNN,
    gradcam,
    load_model as load_checkpoint,
    predict,
    preprocess_hu_roi,
    validate_volume,
)
from detection.scan_inference import detect_and_classify_scan, load_detector  # noqa: E402
from detection.scan_upload import extract_dicom_series  # noqa: E402

MODEL_PATH = (
    APP_DIR
    / "models"
    / "Classifier"
    / "Exp12"
    / "best_residual_3dcnn_exp12_lr1e4.pth"
)
DEFAULT_PROJECT_ROOT = Path(os.environ.get("LIDC_PROJECT_ROOT", r"E:\LIDC_Project"))
DETECTOR_PATH = APP_DIR / "detector_checkpoints" / "baseline" / "best_retinavnet_patch_checkpoint.pth"
MANIFEST_PATH = Path(
    os.environ.get(
        "LIDC_MODEL_MANIFEST",
        str(DEFAULT_PROJECT_ROOT / "results" / "dataset" / "multichannel_64" / "multichannel_manifest.csv"),
    )
)
THRESHOLD = OPERATING_THRESHOLD
EXPECTED_SHAPE = INPUT_SHAPE
SPATIAL_SHAPE = EXPECTED_SHAPE[1:]


@st.cache_resource(show_spinner="Loading the trained model…")
def load_model(model_path: str, device_name: str) -> MultiWindowResidual3DCNN:
    return load_checkpoint(model_path, device_name)


@st.cache_resource(show_spinner="Loading the nodule detector…")
def load_detection_model(model_path: str, device_name: str):
    return load_detector(model_path, device_name)


def load_example(sample_id: str) -> tuple[np.ndarray, dict[str, str]]:
    import pandas as pd

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Model-ready manifest not found: {MANIFEST_PATH}")
    manifest = pd.read_csv(MANIFEST_PATH)
    required = {"sample_id", "patient_id", "split", "binary_label", "status", "tensor_path"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {', '.join(sorted(missing))}")
    rows = manifest[
        (manifest["sample_id"].astype(str) == sample_id)
        & (manifest["split"] == "validation")
        & (manifest["status"] == "success")
    ]
    if rows.empty:
        raise ValueError("The selected validation example is not present in the manifest.")
    row = rows.iloc[0]
    path = Path(str(row["tensor_path"]))
    if not path.is_absolute():
        path = DEFAULT_PROJECT_ROOT / path
    array = np.load(path, allow_pickle=False)
    details = {
        "sample_id": str(row["sample_id"]),
        "patient_id": str(row["patient_id"]),
        "nodule_id": str(row.get("nodule_id", "Not supplied")),
    }
    return array, details


st.set_page_config(page_title="LIDC-IDRI Nodule Classifier", page_icon="🫁", layout="wide")
st.title("LIDC-IDRI Lung Nodule Classifier")
st.caption("Research prototype · 3D residual CNN · three-window nodule crops")

st.warning(
    "Research use only. This prototype is not a medical device, does not diagnose cancer, "
    "and must not guide care. Its output is a model score that requires expert review."
)

with st.expander("What this prototype can do"):
    st.write(
        "It classifies centered nodule crops with the Experiment 12 three-window residual CNN. "
        "It can also accept a single-series DICOM ZIP, use the experimental RetinaVNet "
        "checkpoint to propose candidates, and score those crops with Experiment 12. It does "
        "not segment lungs or classify cancer subtypes. Experiment 12 was selected using "
        "validation ROC-AUC at epoch 49; the held-out test set was not used for this selection. "
        "Validation results at the default 0.5 threshold: ROC-AUC 0.870, average precision "
        "0.818, accuracy 78.5%, sensitivity 75.4%, and specificity 80.8%. These are research "
        "validation metrics, not clinical performance."
    )

device_name = "cuda" if torch.cuda.is_available() else "cpu"
if not MODEL_PATH.is_file():
    st.error(f"Trained checkpoint not found: {MODEL_PATH}")
    st.stop()

source = st.radio(
    "Choose an input",
    ["Try a validation example", "Upload a preprocessed crop", "Upload a DICOM series ZIP"],
    horizontal=True,
)
volume: np.ndarray | None = None
details: dict[str, str] = {}
input_key: str | None = None

try:
    if source == "Try a validation example":
        import pandas as pd

        if MANIFEST_PATH.is_file():
            df = pd.read_csv(MANIFEST_PATH)
            examples = df[(df["split"] == "validation") & (df["status"] == "success")].copy()
            examples = examples[examples["binary_label"].isin([0, 1])]
            if examples.empty:
                st.info("No validation examples are available in the multichannel manifest.")
            else:
                examples["sample_id"] = examples["sample_id"].astype(str)
                selected = st.selectbox(
                    "Validation nodule crop",
                    examples["sample_id"].tolist(),
                    format_func=lambda sample_id: (
                        f"{sample_id} · {examples.loc[examples['sample_id'] == sample_id, 'patient_id'].iloc[0]}"
                    ),
                )
                input_key = f"example:{selected}"
                if st.button("Classify example", type="primary"):
                    volume, details = load_example(selected)
                    volume = validate_volume(volume)
                    model = load_model(str(MODEL_PATH), device_name)
                    malignant_score, label, confidence = predict(volume, model, device_name)
                    heatmap = gradcam(volume, model, device_name, int(malignant_score >= THRESHOLD))
                    st.session_state["classified_crop"] = {
                        "key": input_key,
                        "volume": volume,
                        "details": details,
                        "malignant_score": malignant_score,
                        "label": label,
                        "confidence": confidence,
                        "heatmap": heatmap,
                    }
        else:
            st.info(f"Example manifest not found at {MANIFEST_PATH}. You can still upload a .npy crop.")
    elif source == "Upload a preprocessed crop":
        uploaded = st.file_uploader(
            "Upload a processed 3×64×64×64 .npy tensor or raw-HU ROI .npz",
            type=["npy", "npz"],
            help="Raw-HU .npz files must contain arrays named volume_hu and spacing_mm.",
        )
        if uploaded is not None:
            upload_bytes = uploaded.getvalue()
            input_key = f"upload:{uploaded.name}:{hashlib.sha256(upload_bytes).hexdigest()}"
            if st.button("Classify uploaded crop", type="primary"):
                if uploaded.name.lower().endswith(".npz"):
                    with np.load(io.BytesIO(upload_bytes), allow_pickle=False) as archive:
                        if not {"volume_hu", "spacing_mm"}.issubset(archive.files):
                            raise ValueError("The .npz file must contain volume_hu and spacing_mm arrays.")
                        volume = preprocess_hu_roi(archive["volume_hu"], archive["spacing_mm"])
                    input_description = "Raw HU crop, processed by the app"
                else:
                    volume = validate_volume(np.load(io.BytesIO(upload_bytes), allow_pickle=False))
                    input_description = "Preprocessed crop"
                details = {"sample_id": uploaded.name, "patient_id": input_description, "nodule_id": "Not supplied"}
                model = load_model(str(MODEL_PATH), device_name)
                malignant_score, label, confidence = predict(volume, model, device_name)
                heatmap = gradcam(volume, model, device_name, int(malignant_score >= THRESHOLD))
                st.session_state["classified_crop"] = {
                    "key": input_key,
                    "volume": volume,
                    "details": details,
                    "malignant_score": malignant_score,
                    "label": label,
                    "confidence": confidence,
                    "heatmap": heatmap,
                }
    else:
        uploaded = st.file_uploader(
            "Upload a ZIP containing one CT DICOM series",
            type=["zip"],
            help="Zip one DICOM series at a time. The app reads it temporarily and does not retain the uploaded archive.",
        )
        if not DETECTOR_PATH.is_file():
            st.info(
                f"Whole-scan detection is not ready yet: train a detector checkpoint at {DETECTOR_PATH}. "
                "You can use the crop classifier while detector training is being completed."
            )
        if uploaded is not None:
            upload_bytes = uploaded.getvalue()
            input_key = f"dicom:{uploaded.name}:{hashlib.sha256(upload_bytes).hexdigest()}"
            run_detection = st.button("Detect nodules and score candidates", type="primary", disabled=not DETECTOR_PATH.is_file())
            if run_detection:
                with st.spinner("Reading CT series and scanning overlapping 3D tiles…"):
                    with tempfile.TemporaryDirectory(prefix="lidc_upload_") as temp_dir:
                        zip_path = Path(temp_dir) / "series.zip"
                        zip_path.write_bytes(upload_bytes)
                        series_examples = extract_dicom_series(zip_path, Path(temp_dir) / "dicom")
                        if len(series_examples) != 1:
                            raise ValueError("This upload contains multiple CT series. Zip one SeriesInstanceUID at a time.")
                        detector = load_detection_model(str(DETECTOR_PATH), device_name)
                        classifier = load_model(str(MODEL_PATH), device_name)
                        hu_scan, detections = detect_and_classify_scan(
                            next(iter(series_examples.values())), detector, classifier, device=device_name,
                        )
                    st.session_state["scan_result"] = {
                        "key": input_key,
                        "hu": hu_scan,
                        "detections": detections,
                    }

    scan_result = st.session_state.get("scan_result")
    if source == "Upload a DICOM series ZIP" and scan_result is not None and scan_result.get("key") == input_key:
        st.subheader("Whole-scan candidate results")
        detections = scan_result["detections"]
        if not detections:
            st.info("The detector returned no candidates above its score threshold.")
        else:
            rows = [
                {
                    "Candidate": idx + 1,
                    "Detector score": item["detector_confidence"],
                    "Malignant-pattern score": item["malignancy_pattern_probability"],
                    "Classifier label": item["malignancy_pattern_label"],
                    "Volume coordinates (z,y,x; mm)": str([round(v, 1) for v in item["box_zyx_volume_coordinates_mm"]]),
                }
                for idx, item in enumerate(detections)
            ]
            st.dataframe(rows, width="stretch", hide_index=True)
            candidate_index = st.selectbox("Show candidate on CT", range(len(detections)), format_func=lambda idx: f"Candidate {idx + 1}")
            box = np.asarray(detections[candidate_index]["box_zyx_volume_coordinates_mm"])
            z_index = int(np.clip((box[0] + box[3]) / 2, 0, scan_result["hu"].shape[0] - 1))
            left, right = st.columns(2)
            with left:
                figure, axis = plt.subplots(figsize=(6, 6))
                axis.imshow(scan_result["hu"][z_index], cmap="gray", vmin=-1000, vmax=400)
                axis.add_patch(plt.Rectangle((box[2], box[1]), max(1, box[5] - box[2]), max(1, box[4] - box[1]), fill=False, edgecolor="red", linewidth=2))
                axis.axis("off")
                st.pyplot(figure, clear_figure=True)
                plt.close(figure)
            cam_key = f"{input_key}:candidate:{candidate_index}"
            if st.button("Explain this candidate with Grad-CAM"):
                lower = np.maximum(np.floor(box[:3] - 16).astype(int), 0)
                upper = np.minimum(np.ceil(box[3:] + 16).astype(int), scan_result["hu"].shape)
                crop = scan_result["hu"][lower[0]:upper[0], lower[1]:upper[1], lower[2]:upper[2]]
                crop_input = preprocess_hu_roi(crop, np.ones(3, dtype=np.float32))
                classifier = load_model(str(MODEL_PATH), device_name)
                target_class = int(detections[candidate_index]["malignancy_pattern_probability"] >= THRESHOLD)
                heatmap = gradcam(crop_input, classifier, device_name, target_class)
                st.session_state["scan_gradcam"] = {"key": cam_key, "input": crop_input, "heatmap": heatmap}
            explain = st.session_state.get("scan_gradcam")
            if explain is not None and explain.get("key") == cam_key:
                with right:
                    explain_slice = st.slider("Grad-CAM slice", 0, 63, 32, key=cam_key)
                    figure, axis = plt.subplots(figsize=(6, 6))
                    axis.imshow(explain["input"][0, explain_slice], cmap="gray", vmin=0, vmax=1)
                    axis.imshow(explain["heatmap"][explain_slice], cmap="jet", alpha=0.4, vmin=0, vmax=1)
                    axis.axis("off")
                    st.pyplot(figure, clear_figure=True)
                    plt.close(figure)
                    st.caption("Grad-CAM shows classifier influence for the selected predicted class; it is not a lesion segmentation.")
            st.caption("The red box is a detector proposal on the resampled CT. Detector score and malignancy-pattern score are separate experimental outputs.")

    result = st.session_state.get("classified_crop")
    if result is not None and result.get("key") == input_key:
        volume = result["volume"]
        details = result["details"]
        malignant_score = result["malignant_score"]
        label = result["label"]
        confidence = result["confidence"]
        heatmap = result["heatmap"]

    if volume is not None:
        st.subheader("Model output")
        left, right = st.columns([1, 1])
        with left:
            st.metric("Predicted pattern", label)
            st.metric("Malignant-class score", f"{malignant_score:.1%}")
            st.caption(f"Decision threshold: {THRESHOLD:.2f}. Score is not a calibrated cancer probability.")
        with right:
            st.write("Lung-window input and Grad-CAM · volume axis 0")
            slice_index = st.slider("Slice", 0, SPATIAL_SHAPE[0] - 1, SPATIAL_SHAPE[0] // 2)
            figure, axis = plt.subplots(figsize=(5, 5))
            axis.imshow(volume[0, slice_index], cmap="gray", vmin=0, vmax=1)
            axis.imshow(heatmap[slice_index], cmap="jet", alpha=0.38, vmin=0, vmax=1)
            axis.axis("off")
            st.pyplot(figure, clear_figure=True)
            plt.close(figure)
            st.caption("Grad-CAM highlights regions that influenced this model output; it is not a lesion segmentation.")
        st.caption(
            f"Sample: {details.get('sample_id', '—')} · Patient: {details.get('patient_id', '—')} · "
            f"Nodule: {details.get('nodule_id', '—')} · Predicted-class score: {confidence:.1%}"
        )
except Exception as exc:
    st.error(str(exc))

# with st.expander("Held-out test performance reported by the project"):
#     st.write(
#         "Experiment 07's final test report covers 581 nodule records from 113 patients. "
#         "Reported accuracy was 75.4%, sensitivity 76.3%, specificity 74.7%, and ROC AUC 0.841. "
#         "These are retrospective dataset results, not a measure of clinical performance."
#     )
#     st.caption(
#         "Binary labels group LIDC malignancy ratings 1–2 as benign and 4–5 as malignant; "
#         "rating 3 was excluded. The operating threshold (0.50098) was selected from grouped "
#         "development out-of-fold predictions before the held-out test evaluation."
#     )
#     st.warning(
#         "A data audit found two exact-duplicate ROI groups in the test split whose members have "
#         "opposite binary labels (four records). Identical inputs receive identical model scores, "
#         "so these reported metrics need this label-conflict caveat until the source annotations are adjudicated."
#     )

