"""CNN tumor detector and U-Net segmenter wrappers (Demo + Real Model modes).

In Demo mode:
  - Uses ground-truth synthetic blob metadata when available.
  - Otherwise runs a deterministic bright-region heuristic (excluding the outer
    skull ring) so uploaded PNG/JPG/NIfTI slices still behave sensibly.

In Real model mode:
  - Loads ``cnn_detector.h5`` and ``unet_segmenter.h5`` using TensorFlow/Keras.
  - Gracefully reports missing model files or TensorFlow unavailability so the
    UI can display a friendly message and fall back to Demo mode.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


CNN_MODEL_PATH = Path("cnn_detector.h5")
UNET_MODEL_PATH = Path("unet_segmenter.h5")
DEMO_MODE_LABEL = "DEMO MODE: synthetic image, simulated model output"
REAL_MODE_LABEL = "REAL MODEL MODE: cnn_detector.h5 + unet_segmenter.h5"


def load_real_models(
    cnn_path: Path = CNN_MODEL_PATH,
    unet_path: Path = UNET_MODEL_PATH,
) -> Tuple[Optional[object], Optional[object], str, bool]:
    """Attempt to load Keras CNN detector and U-Net segmenter weights.

    Returns:
        ``(cnn_model, unet_model, status_message, is_loaded)``
    """
    missing = [str(p) for p in (cnn_path, unet_path) if not p.is_file()]
    if missing:
        msg = (
            f"Real model file(s) not found: {', '.join(missing)}. "
            "Falling back to Demo mode (simulated model output)."
        )
        return None, None, msg, False

    try:
        import tensorflow as tf  # type: ignore

        cnn_model = tf.keras.models.load_model(str(cnn_path), compile=False)
        unet_model = tf.keras.models.load_model(str(unet_path), compile=False)
        return (
            cnn_model,
            unet_model,
            "Loaded cnn_detector.h5 and unet_segmenter.h5 successfully.",
            True,
        )
    except ImportError:
        return (
            None,
            None,
            "TensorFlow is not installed in this Python environment. "
            "Falling back to Demo mode (simulated model output).",
            False,
        )
    except Exception as exc:  # pragma: no cover - defensive fallback
        return (
            None,
            None,
            f"Could not load Keras models ({exc}). "
            "Falling back to Demo mode (simulated model output).",
            False,
        )


def _simulate_from_heuristic(img_norm: np.ndarray) -> Tuple[float, np.ndarray]:
    """Simulate CNN probability and U-Net probability map on an uploaded slice.

    Excludes the outer skull ring via morphological erosion of the filled head
    contour, then highlights bright hyperintense intra-cranial regions.
    """
    h, w = img_norm.shape
    head = (img_norm > 0.08).astype(np.uint8)

    # Fill outer head contour so dark ventricles do not punch holes in mask
    contours, _ = cv2.findContours(head, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(head)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(filled, [largest], -1, 1, thickness=cv2.FILLED)

    # Erode inward to remove outer bright skull ring and thin CSF border
    ksize = max(7, int(round(min(h, w) * 0.095)))
    if ksize % 2 == 0:
        ksize += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    interior = cv2.erode(filled, kernel, iterations=1) > 0

    tissue_vals = img_norm[interior & (img_norm > 0.16)]
    if tissue_vals.size < 20:
        return 0.06, np.zeros((h, w), dtype=np.float32)

    median_val = float(np.median(tissue_vals))
    threshold = max(0.62, min(0.80, median_val + 0.24))
    raw_blob = (interior & (img_norm >= threshold)).astype(np.uint8)

    # Mild morphological cleanup to smooth edges and drop single-pixel noise
    clean_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean = cv2.morphologyEx(raw_blob, cv2.MORPH_OPEN, clean_k)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, clean_k)

    # Build smooth probability map centered above 0.5 on detected blob pixels
    prob_map = cv2.GaussianBlur(clean.astype(np.float32), (3, 3), sigmaX=0.8)
    prob_map = np.clip(prob_map, 0.0, 1.0)
    if int(np.sum(clean)) >= 10:
        prob_map = np.where(clean > 0, np.maximum(prob_map, 0.85), prob_map * 0.35)

    brain_pixels = max(int(np.sum(img_norm > 0.02)), 1)
    area_ratio = float(np.sum(prob_map > 0.5)) / brain_pixels
    if int(np.sum(prob_map > 0.5)) < 10:
        cnn_prob = 0.08
    else:
        cnn_prob = float(min(0.97, 0.78 + min(0.19, area_ratio * 2.2)))

    return cnn_prob, prob_map.astype(np.float32)


def predict_demo(
    img_norm: np.ndarray,
    demo_meta: Optional[Dict[str, object]] = None,
) -> Tuple[float, np.ndarray]:
    """Run simulated CNN detection and U-Net segmentation in Demo mode."""
    h, w = img_norm.shape

    if demo_meta is not None and "gt_mask" in demo_meta:
        gt_mask = np.asarray(demo_meta["gt_mask"], dtype=np.float32)
        resized = cv2.resize(gt_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        has_tumor = bool(demo_meta.get("has_tumor", False))

        if not has_tumor or int(np.sum(resized > 0.5)) < 10:
            # Low baseline noise probability map (stays well below 0.5)
            return 0.07, np.zeros((h, w), dtype=np.float32)

        # Realistic soft-edged probability map resembling U-Net sigmoid output
        soft = cv2.GaussianBlur(resized, (3, 3), sigmaX=0.7)
        prob_map = np.clip(soft, 0.0, 1.0)
        prob_map = np.where(resized > 0.5, np.maximum(prob_map, 0.88), prob_map * 0.45)

        brain_pixels = max(int(np.sum(img_norm > 0.02)), 1)
        area_ratio = float(np.sum(prob_map > 0.5)) / brain_pixels
        # Larger synthetic lesions yield slightly higher simulated confidence
        cnn_prob = float(min(0.98, 0.84 + min(0.14, area_ratio * 1.6)))
        return cnn_prob, prob_map.astype(np.float32)

    return _simulate_from_heuristic(img_norm)


def predict_real(
    img_norm: np.ndarray,
    cnn_model: object,
    unet_model: object,
) -> Tuple[float, np.ndarray]:
    """Run real Keras CNN detector and U-Net segmenter models."""
    batch = img_norm.astype(np.float32)[np.newaxis, :, :, np.newaxis]

    cnn_out = np.asarray(cnn_model.predict(batch, verbose=0)).squeeze()
    tumor_prob = float(np.clip(cnn_out.item() if cnn_out.ndim == 0 else cnn_out[-1], 0.0, 1.0))

    unet_out = np.asarray(unet_model.predict(batch, verbose=0))
    prob_map = np.squeeze(unet_out).astype(np.float32)
    if prob_map.shape != img_norm.shape:
        prob_map = cv2.resize(
            prob_map, (img_norm.shape[1], img_norm.shape[0]), interpolation=cv2.INTER_LINEAR
        )
    prob_map = np.clip(prob_map, 0.0, 1.0)
    return tumor_prob, prob_map
