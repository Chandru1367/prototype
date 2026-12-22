"""Quantitative tumor analysis, overlay rendering, and report generation.

Implements the exact project specification:
  - Binary mask: predicted probability > 0.5; fewer than 10 pixels -> no tumor
  - Border: outer contours drawn on the slice in red
  - Centroid: green cross at the tumor mask centroid
  - Location: mask centroid vs. brain centroid (upper/lower, left/right;
    "central" if within 5% of image size on both axes)
  - Size: mask pixels * pixel area (mm²); brain share = mask / (img > 0.02)
  - Severity:
      * brain share < 2%  -> level 1
      * brain share 2-6%  -> level 2
      * brain share > 6%  -> level 3
      * +1 if number of separate tumor regions > 1
      * score 1 -> Low (green), 2 -> Medium (amber), >= 3 -> High (red)
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image


MASK_THRESHOLD = 0.5
MIN_MASK_PIXELS = 10
BRAIN_INTENSITY_THRESHOLD = 0.02
CENTRAL_FRACTION = 0.05

SEVERITY_STYLES: Dict[str, Dict[str, str]] = {
    "Low": {"bg": "#DCFCE7", "fg": "#166534", "border": "#86EFAC"},
    "Medium": {"bg": "#FEF3C7", "fg": "#92400E", "border": "#FCD34D"},
    "High": {"bg": "#FEE2E2", "fg": "#991B1B", "border": "#FCA5A5"},
}


def compute_location(
    mask_cx: float,
    mask_cy: float,
    brain_cx: float,
    brain_cy: float,
    width: int,
    height: int,
) -> str:
    """Describe tumor location relative to the brain centroid."""
    dx = mask_cx - brain_cx
    dy = mask_cy - brain_cy

    x_tol = CENTRAL_FRACTION * width
    y_tol = CENTRAL_FRACTION * height

    parts: List[str] = []
    if abs(dy) > y_tol:
        parts.append("upper" if dy < 0 else "lower")
    if abs(dx) > x_tol:
        parts.append("left" if dx < 0 else "right")

    if not parts:
        return "central"
    return f"{' '.join(parts)} of the image"


def compute_severity(brain_share_pct: float, num_regions: int) -> Tuple[str, int]:
    """Compute severity label and numeric score from brain share and region count."""
    if brain_share_pct < 2.0:
        size_level = 1
    elif brain_share_pct <= 6.0:
        size_level = 2
    else:
        size_level = 3

    score = size_level + (1 if num_regions > 1 else 0)
    if score == 1:
        return "Low", score
    if score == 2:
        return "Medium", score
    return "High", score


def render_overlay(
    img_norm: np.ndarray,
    mask: np.ndarray,
    centroid: Tuple[float, float] | None,
    display_size: int = 384,
) -> np.ndarray:
    """Render an RGB overlay with a red outer tumor contour and green centroid cross."""
    h, w = img_norm.shape
    scale_x = display_size / max(w, 1)
    scale_y = display_size / max(h, 1)

    base_u8 = np.clip(img_norm * 255.0, 0, 255).astype(np.uint8)
    base_up = cv2.resize(base_u8, (display_size, display_size), interpolation=cv2.INTER_LINEAR)
    overlay = cv2.cvtColor(base_up, cv2.COLOR_GRAY2RGB)

    if int(mask.sum()) >= MIN_MASK_PIXELS:
        mask_up = cv2.resize(
            mask.astype(np.uint8), (display_size, display_size), interpolation=cv2.INTER_NEAREST
        )
        contours, _ = cv2.findContours(
            mask_up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        # Draw outer tumor border in crisp medical red
        cv2.drawContours(overlay, contours, -1, (220, 38, 38), thickness=2)

        if centroid is not None:
            cx_px = int(round(centroid[0] * scale_x))
            cy_px = int(round(centroid[1] * scale_y))
            arm = max(6, display_size // 40)
            # Draw green cross at mask centroid
            cv2.line(overlay, (cx_px - arm, cy_px), (cx_px + arm, cy_px), (22, 163, 74), 2)
            cv2.line(overlay, (cx_px, cy_px - arm), (cx_px, cy_px + arm), (22, 163, 74), 2)

    return overlay


def analyze_slice(
    img_norm: np.ndarray,
    prob_map: np.ndarray,
    tumor_prob: float,
    detection_threshold: float = 0.5,
    pixel_area_mm2: float = 1.0,
) -> Dict[str, object]:
    """Run full detection and quantitative tumor analysis on a normalized slice."""
    h, w = img_norm.shape
    mask = (prob_map > MASK_THRESHOLD).astype(np.uint8)
    mask_pixels = int(np.sum(mask))

    brain_mask = img_norm > BRAIN_INTENSITY_THRESHOLD
    brain_pixels = int(np.sum(brain_mask))

    # Stop early if CNN probability is below threshold or mask has < 10 pixels
    if tumor_prob < detection_threshold:
        overlay = render_overlay(img_norm, np.zeros_like(mask), None)
        return {
            "detected": False,
            "reason": "below_threshold",
            "tumor_prob": float(tumor_prob),
            "threshold": float(detection_threshold),
            "mask": np.zeros_like(mask),
            "prob_map": prob_map,
            "overlay": overlay,
            "mask_pixels": mask_pixels,
            "brain_pixels": brain_pixels,
        }

    if mask_pixels < MIN_MASK_PIXELS:
        overlay = render_overlay(img_norm, np.zeros_like(mask), None)
        return {
            "detected": False,
            "reason": "mask_too_small",
            "tumor_prob": float(tumor_prob),
            "threshold": float(detection_threshold),
            "mask": mask,
            "prob_map": prob_map,
            "overlay": overlay,
            "mask_pixels": mask_pixels,
            "brain_pixels": brain_pixels,
        }

    # Mask centroid
    ys, xs = np.nonzero(mask)
    mask_cx = float(np.mean(xs))
    mask_cy = float(np.mean(ys))

    # Brain centroid (fallback to image center if empty)
    if brain_pixels > 0:
        bys, bxs = np.nonzero(brain_mask)
        brain_cx = float(np.mean(bxs))
        brain_cy = float(np.mean(bys))
    else:
        brain_cx = w / 2.0
        brain_cy = h / 2.0

    # Separate tumor regions via 8-connected components (exclude background 0)
    num_labels, _ = cv2.connectedComponents(mask, connectivity=8)
    num_regions = max(int(num_labels) - 1, 1)

    location = compute_location(mask_cx, mask_cy, brain_cx, brain_cy, w, h)
    area_mm2 = float(mask_pixels) * float(pixel_area_mm2)
    brain_share_pct = (mask_pixels / brain_pixels) * 100.0 if brain_pixels > 0 else 0.0
    severity, severity_score = compute_severity(brain_share_pct, num_regions)

    overlay = render_overlay(img_norm, mask, (mask_cx, mask_cy))

    return {
        "detected": True,
        "reason": "positive",
        "tumor_prob": float(tumor_prob),
        "threshold": float(detection_threshold),
        "mask": mask,
        "prob_map": prob_map,
        "overlay": overlay,
        "mask_pixels": mask_pixels,
        "brain_pixels": brain_pixels,
        "area_mm2": area_mm2,
        "brain_share_pct": brain_share_pct,
        "num_regions": num_regions,
        "location": location,
        "severity": severity,
        "severity_score": severity_score,
        "mask_centroid": (mask_cx, mask_cy),
        "brain_centroid": (brain_cx, brain_cy),
    }


def image_to_png_bytes(image_rgb: np.ndarray) -> bytes:
    """Encode an RGB uint8 NumPy image into in-memory PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(image_rgb).save(buf, format="PNG")
    return buf.getvalue()


def generate_report_text(
    result: Dict[str, object],
    mode_label: str,
    source_name: str,
    pixel_area_mm2: float,
) -> str:
    """Build a plain-text summary report suitable for download."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "================================================================",
        "  BRAIN TUMOR DETECTION AND SEGMENTATION - MRI ANALYSIS REPORT  ",
        "================================================================",
        f"Generated:            {timestamp}",
        f"Mode:                 {mode_label}",
        f"Input source:         {source_name}",
        f"Detection threshold:  {result['threshold']:.2f}",
        f"Pixel area setting:   {pixel_area_mm2:.2f} mm²",
        "----------------------------------------------------------------",
        f"Tumor probability:    {result['tumor_prob'] * 100:.1f}% ({result['tumor_prob']:.3f})",
    ]

    if not result["detected"]:
        lines.extend(
            [
                "Tumor detected:       No",
                "Finding:              No tumor detected in this slice",
            ]
        )
    else:
        lines.extend(
            [
                "Tumor detected:       Yes",
                f"Location:             {result['location']}",
                f"Size (area):          {result['area_mm2']:.1f} mm² ({result['mask_pixels']} px)",
                f"Brain share:          {result['brain_share_pct']:.2f}%",
                f"Tumor regions:        {result['num_regions']}",
                f"Severity level:       {result['severity']} (score {result['severity_score']})",
            ]
        )

    lines.extend(
        [
            "----------------------------------------------------------------",
            "Decision support only, not a clinical diagnosis.",
            "Processed locally in memory. No patient data was stored or sent.",
            "================================================================",
        ]
    )
    return "\n".join(lines) + "\n"
