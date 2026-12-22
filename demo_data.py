"""Synthetic brain MRI slice generator for Demo Mode.

Generates deterministic, brain-like axial MRI slices entirely in memory using
NumPy and OpenCV:
  - Bright outer skull ring with dark CSF gap
  - Soft-textured brain parenchyma ellipse
  - Darker paired lateral ventricles
  - Optional irregular bright tumor blob(s) with subtle edema halo
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


# Sample scan options shown in the Analyze tab dropdown
SAMPLE_NO_TUMOR = "No tumor (Normal slice)"
SAMPLE_SMALL = "Small tumor (Low severity)"
SAMPLE_MEDIUM = "Medium tumor (Medium severity)"
SAMPLE_LARGE = "Large tumor (High severity)"

SAMPLE_OPTIONS: List[str] = [
    SAMPLE_SMALL,
    SAMPLE_MEDIUM,
    SAMPLE_LARGE,
    SAMPLE_NO_TUMOR,
]


def _make_irregular_blob(
    yy: np.ndarray,
    xx: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a smooth, irregular organic tumor mask using angular harmonics."""
    dx = (xx - cx) / max(rx, 1e-6)
    dy = (yy - cy) / max(ry, 1e-6)
    theta = np.arctan2(dy, dx)
    dist = np.sqrt(dx * dx + dy * dy)

    # Low-order harmonic perturbation yields realistic irregular borders
    p1, p2, p3 = rng.uniform(0.0, 2.0 * np.pi, size=3)
    boundary = (
        1.0
        + 0.14 * np.cos(2.0 * theta + p1)
        + 0.11 * np.sin(3.0 * theta + p2)
        + 0.06 * np.cos(5.0 * theta + p3)
    )
    return (dist <= boundary).astype(np.float32)


def generate_synthetic_brain(
    blobs: List[Dict[str, float]] | None = None,
    size: int = 256,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Generate a synthetic axial brain MRI slice and matching tumor mask.

    Args:
        blobs: Optional list of dicts with keys ``cx``, ``cy``, ``rx``, ``ry``
            specified as normalized coordinates in ``[0, 1]``.
        size: Output square resolution (default 256x256).
        seed: Random seed for reproducible tissue texture and tumor shape.

    Returns:
        Tuple of ``(image, mask, has_tumor)`` where ``image`` and ``mask`` are
        ``float32`` arrays of shape ``(size, size)`` in ``[0.0, 1.0]``.
    """
    rng = np.random.default_rng(seed)
    coords = np.linspace(0.0, 1.0, size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    # Normalized anatomical ellipses centered in the frame
    cx, cy = 0.50, 0.50
    skull_outer = (((xx - cx) / 0.39) ** 2 + ((yy - cy) / 0.45) ** 2) <= 1.0
    skull_inner = (((xx - cx) / 0.362) ** 2 + ((yy - cy) / 0.422) ** 2) <= 1.0
    brain_ellipse = (((xx - cx) / 0.342) ** 2 + ((yy - cy) / 0.402) ** 2) <= 1.0

    # Mild cortical-style contour wobble on the outer brain edge
    angle = np.arctan2((yy - cy) / 0.402, (xx - cx) / 0.342)
    radial = np.sqrt(((xx - cx) / 0.342) ** 2 + ((yy - cy) / 0.402) ** 2)
    brain_wobble = 1.0 + 0.022 * np.sin(7.0 * angle + 0.4) + 0.015 * np.cos(11.0 * angle)
    brain_mask = (radial <= brain_wobble) & skull_inner

    image = np.zeros((size, size), dtype=np.float32)

    # Outer skull ring (bright) with dark CSF band separating it from cortex
    skull_ring = skull_outer & (~skull_inner)
    image[skull_ring] = 0.58

    # Soft tissue texture: low-frequency smoothed noise + fine grain
    low_freq = rng.normal(0.0, 1.0, (size // 8, size // 8)).astype(np.float32)
    low_freq = cv2.resize(low_freq, (size, size), interpolation=cv2.INTER_CUBIC)
    low_freq = cv2.GaussianBlur(low_freq, (0, 0), sigmaX=4.0)
    low_freq = (low_freq - low_freq.mean()) / (low_freq.std() + 1e-6)

    mid_freq = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    mid_freq = cv2.GaussianBlur(mid_freq, (0, 0), sigmaX=2.2)
    mid_freq = (mid_freq - mid_freq.mean()) / (mid_freq.std() + 1e-6)

    # Slightly brighter inner white-matter gradient
    wm_grad = np.clip(1.0 - 0.55 * (radial ** 2), 0.0, 1.0)
    tissue = 0.36 + 0.09 * wm_grad + 0.032 * low_freq + 0.018 * mid_freq
    image[brain_mask] = np.clip(tissue[brain_mask], 0.16, 0.56)

    # Subtle organic interhemispheric fissure (midline)
    mid_wave = cx + 0.0025 * np.sin(24.0 * yy + 0.6)
    fissure_prof = np.exp(-0.5 * ((xx - mid_wave) / 0.0032) ** 2)
    fissure_zone = ((yy < 0.37) | (yy > 0.63)) & brain_mask
    image = np.where(fissure_zone, image * (1.0 - 0.35 * fissure_prof), image)

    # Paired darker lateral ventricles (slightly tilted butterfly shape)
    lv_left = (((xx - 0.455) * np.cos(-0.22) - (yy - 0.49) * np.sin(-0.22)) / 0.036) ** 2 + (
        ((xx - 0.455) * np.sin(-0.22) + (yy - 0.49) * np.cos(-0.22)) / 0.098
    ) ** 2 <= 1.0
    lv_right = (((xx - 0.545) * np.cos(0.22) - (yy - 0.49) * np.sin(0.22)) / 0.036) ** 2 + (
        ((xx - 0.545) * np.sin(0.22) + (yy - 0.49) * np.cos(0.22)) / 0.098
    ) ** 2 <= 1.0
    # Soften ventricle borders slightly
    vent_mask = ((lv_left | lv_right) & brain_mask).astype(np.float32)
    vent_soft = cv2.GaussianBlur(vent_mask, (0, 0), sigmaX=1.8)
    image = image * (1.0 - 0.78 * vent_soft) + 0.06 * vent_soft

    # Optional bright irregular tumor blob(s)
    tumor_mask = np.zeros((size, size), dtype=np.float32)
    has_tumor = bool(blobs)
    if blobs:
        for b in blobs:
            blob = _make_irregular_blob(
                yy, xx, b["cx"], b["cy"], b["rx"], b["ry"], rng
            )
            blob = blob * brain_mask.astype(np.float32)
            tumor_mask = np.maximum(tumor_mask, blob)

        # Realistic FLAIR-like hyperintense tumor core + gentle rim
        halo = cv2.GaussianBlur(tumor_mask, (0, 0), sigmaX=size * 0.020)
        core = cv2.GaussianBlur(tumor_mask, (0, 0), sigmaX=size * 0.008)
        bright_core = 0.84 + 0.08 * np.clip(low_freq, -1.0, 1.0)
        image = np.where(
            brain_mask,
            image * (1.0 - 0.42 * halo) + 0.62 * 0.42 * halo,
            image,
        )
        image = np.where(
            brain_mask,
            image * (1.0 - core) + bright_core * core,
            image,
        )

    # Mild scanner grain restricted inside head region so background stays 0.0
    head_mask = skull_outer | brain_mask
    grain = rng.normal(0.0, 0.012, (size, size)).astype(np.float32)
    image[head_mask] = np.clip(image[head_mask] + grain[head_mask], 0.03, 1.0)
    image[~head_mask] = 0.0

    # Smooth edges of skull ring slightly without bleeding into background
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=0.8)
    image[head_mask] = blurred[head_mask]
    image[~head_mask] = 0.0

    return np.clip(image, 0.0, 1.0).astype(np.float32), tumor_mask.astype(np.float32), has_tumor


def get_sample_scan(sample_name: str, size: int = 256) -> Dict[str, object]:
    """Return a built-in synthetic MRI sample scan and demo ground-truth metadata.

    Sample designs align with the severity formula:
      - Small tumor: ~1.2% brain share, 1 region  -> Low
      - Medium tumor: ~3.8% brain share, 1 region -> Medium
      - Large tumor: ~8.5% brain share, 2 regions -> High
      - No tumor: 0% brain share                  -> No tumor detected
    """
    configs: Dict[str, Dict[str, object]] = {
        SAMPLE_NO_TUMOR: {
            "blobs": [],
            "seed": 101,
            "description": "Normal synthetic axial brain slice without any tumor lesion.",
        },
        SAMPLE_SMALL: {
            "blobs": [{"cx": 0.63, "cy": 0.34, "rx": 0.038, "ry": 0.036}],
            "seed": 202,
            "description": "Single small irregular tumor in the upper-right hemisphere.",
        },
        SAMPLE_MEDIUM: {
            "blobs": [{"cx": 0.36, "cy": 0.63, "rx": 0.072, "ry": 0.062}],
            "seed": 303,
            "description": "Single medium irregular tumor in the lower-left hemisphere.",
        },
        SAMPLE_LARGE: {
            "blobs": [
                {"cx": 0.35, "cy": 0.39, "rx": 0.115, "ry": 0.098},
                {"cx": 0.60, "cy": 0.63, "rx": 0.056, "ry": 0.050},
            ],
            "seed": 404,
            "description": "Large multi-focal synthetic tumor (primary + satellite lesion).",
        },
    }

    if sample_name not in configs:
        raise ValueError(f"Unknown sample scan: {sample_name}")

    cfg = configs[sample_name]
    image, mask, has_tumor = generate_synthetic_brain(
        blobs=cfg["blobs"], size=size, seed=int(cfg["seed"])
    )
    return {
        "name": sample_name,
        "image": image,
        "demo_meta": {
            "gt_mask": mask,
            "has_tumor": has_tumor,
            "source": "synthetic_sample",
            "description": cfg["description"],
        },
    }


def save_sample_images(output_dir: str | Path = "samples") -> List[Path]:
    """Save the 3 tumor sample MRI slices (small, medium, large) as PNG files."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    mapping = [
        (SAMPLE_SMALL, "sample_small_tumor.png"),
        (SAMPLE_MEDIUM, "sample_medium_tumor.png"),
        (SAMPLE_LARGE, "sample_large_tumor.png"),
    ]
    saved: List[Path] = []
    for sample_name, filename in mapping:
        sample = get_sample_scan(sample_name, size=256)
        img_u8 = np.clip(sample["image"] * 255.0, 0, 255).astype(np.uint8)
        dest = out_path / filename
        cv2.imwrite(str(dest), img_u8)
        saved.append(dest)
    return saved


if __name__ == "__main__":
    paths = save_sample_images()
    for p in paths:
        print(f"Saved {p}")
