# Brain Tumor Detection and Segmentation from MRI using Deep Learning

A clean, modular Streamlit web prototype that acts as a **decision-support tool** for radiologists screening axial brain MRI slices.

> **Disclaimer:** Decision-support prototype. Not a clinical diagnosis.

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the app:
   ```bash
   streamlit run app.py
   ```
3. Open the local URL shown in your terminal (usually `http://localhost:8501`).

## Project Structure

- `app.py` — Streamlit UI (Header, Sidebar, `Analyze` / `Pipeline` / `About` tabs, Report Card, downloads)
- `preprocess.py` — File type validation, in-memory NIfTI/PNG/JPG loading, slice extraction, 128×128 normalization
- `model.py` — Cached Keras `.h5` loader (`cnn_detector.h5`, `unet_segmenter.h5`) and Demo mode simulator
- `analysis.py` — Exact mask thresholding, outer contour & centroid overlay, location, size (mm² & % of brain), region count, severity scoring, and TXT/PNG export
- `demo_data.py` — Synthetic brain MRI generator and script to produce the `/samples` images
- `samples/` — 3 sample synthetic MRI slices (`sample_small_tumor.png`, `sample_medium_tumor.png`, `sample_large_tumor.png`)
- `requirements.txt` — Python package dependencies

## What Is Real vs. What Is Simulated

| Component | Status | Notes |
| --- | --- | --- |
| File upload, validation & error handling | **Real** | Rejects unsupported extensions with the exact required message |
| In-memory NIfTI (`.nii`, `.nii.gz`) & image loading | **Real** | Uses `nibabel` + `io.BytesIO`; zero disk storage |
| Normalization to `128×128` | **Real** | Preserves zero background for accurate brain pixel counts |
| Mask analysis, contours, centroid, area, severity | **Real** | Exact specification (`p > 0.5`, min 10 px, 5% central band, Low/Medium/High) |
| Overlay PNG & report TXT downloads | **Real** | Generated directly in memory |
| Real Keras model loader | **Real (hooks ready)** | Loads `cnn_detector.h5` & `unet_segmenter.h5` if present and TensorFlow is installed |
| Synthetic brain MRI images | **Simulated (Demo mode)** | Generated procedurally in `demo_data.py` |
| CNN probability & U-Net mask in Demo mode | **Simulated (Demo mode)** | Clearly labeled on every result |

## Enabling Real Model Mode

Place trained Keras weight files in the same folder as `app.py`:
- `cnn_detector.h5` — binary classifier taking `(1, 128, 128, 1)` normalized slice
- `unet_segmenter.h5` — U-Net segmenter outputting `(1, 128, 128, 1)` probability map

Install TensorFlow (Python 3.9–3.12 recommended on Windows), then select **Real model mode** in the sidebar. If either file or TensorFlow is missing, the app shows a friendly notice and automatically falls back to Demo mode.

---
*Decision-support prototype. Not a clinical diagnosis.*
