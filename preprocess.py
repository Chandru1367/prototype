"""MRI image loading, validation, slice extraction, and preprocessing.

All file parsing happens strictly in memory (via io.BytesIO) so no patient
data is ever written to disk or uploaded anywhere.
"""

from __future__ import annotations

import gzip
import io
from typing import Dict, Tuple

import cv2
import nibabel as nib
import numpy as np
from PIL import Image


IMG_SIZE = 128
SUPPORTED_EXTENSIONS = (".nii.gz", ".nii", ".png", ".jpg", ".jpeg")
UNSUPPORTED_FILE_MESSAGE = "Unsupported file type. Upload NIfTI, PNG or JPG."


def validate_file_type(filename: str) -> Tuple[bool, str]:
    """Validate an uploaded filename against supported MRI/image extensions.

    Checks ``.nii.gz`` before ``.nii`` so double extensions are handled safely.
    """
    lower = (filename or "").strip().lower()
    if any(lower.endswith(ext) for ext in SUPPORTED_EXTENSIONS):
        return True, ""
    return False, UNSUPPORTED_FILE_MESSAGE


def is_nifti_filename(filename: str) -> bool:
    """Return True if the filename ends with .nii or .nii.gz."""
    lower = (filename or "").strip().lower()
    return lower.endswith(".nii") or lower.endswith(".nii.gz")


def _load_nifti_from_memory(file_bytes: bytes, filename: str) -> np.ndarray:
    """Parse a NIfTI (.nii or .nii.gz) volume purely in memory."""
    lower = filename.strip().lower()
    raw_stream = io.BytesIO(file_bytes)

    if lower.endswith(".nii.gz"):
        with gzip.GzipFile(fileobj=raw_stream, mode="rb") as gz:
            decompressed = gz.read()
        fh = nib.FileHolder(fileobj=io.BytesIO(decompressed))
    else:
        fh = nib.FileHolder(fileobj=raw_stream)

    img = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
    data = np.asanyarray(img.dataobj).astype(np.float32)

    # Replace NaN/Inf values safely
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    return data


def load_uploaded_file(file_bytes: bytes, filename: str) -> Dict[str, object]:
    """Load an uploaded NIfTI, PNG, or JPG file completely in memory.

    Returns a dictionary containing:
      - ``kind``: ``"nifti"`` or ``"image"``
      - ``data``: 2D array (for image) or 3D/4D volume (for NIfTI)
      - ``num_slices``: number of axial slices (1 for standard 2D images)
      - ``default_slice``: suggested starting slice index
      - ``filename``: original filename
    """
    is_valid, err_msg = validate_file_type(filename)
    if not is_valid:
        raise ValueError(err_msg)

    if is_nifti_filename(filename):
        volume = _load_nifti_from_memory(file_bytes, filename)
        if volume.ndim == 4:
            # Take the first modality channel (e.g., FLAIR) for 2D screening
            volume = volume[:, :, :, 0]
        if volume.ndim == 2:
            volume = volume[:, :, np.newaxis]
        if volume.ndim != 3:
            raise ValueError(f"Unsupported NIfTI volume shape: {volume.shape}")

        num_slices = int(volume.shape[2])
        # Pick the axial slice with highest signal energy as a helpful default
        slice_means = np.mean(np.abs(volume), axis=(0, 1))
        default_slice = int(np.argmax(slice_means)) if num_slices > 0 else 0

        return {
            "kind": "nifti",
            "data": volume,
            "num_slices": num_slices,
            "default_slice": default_slice,
            "filename": filename,
        }

    # Standard 2D image formats (PNG, JPG, JPEG) converted to grayscale
    pil_img = Image.open(io.BytesIO(file_bytes)).convert("L")
    img_2d = np.asarray(pil_img, dtype=np.float32)
    return {
        "kind": "image",
        "data": img_2d,
        "num_slices": 1,
        "default_slice": 0,
        "filename": filename,
    }


def extract_slice(loaded: Dict[str, object], slice_index: int = 0) -> np.ndarray:
    """Extract a single 2D slice as float32 from a loaded upload dictionary."""
    data = loaded["data"]
    if loaded["kind"] == "nifti":
        max_idx = data.shape[2] - 1
        idx = int(np.clip(slice_index, 0, max_idx))
        slice_2d = data[:, :, idx]
        # Rotate 90° counterclockwise for intuitive radiological axial view
        return np.rot90(slice_2d).astype(np.float32)
    return np.asarray(data, dtype=np.float32)


def normalize_slice(image_2d: np.ndarray, target_size: int = IMG_SIZE) -> np.ndarray:
    """Normalize a 2D MRI slice to [0, 1] and resize to target_size x target_size.

    Preserves zero-intensity background so the downstream brain pixel check
    (intensity > 0.02) stays accurate on both synthetic and real MRI scans.
    """
    arr = np.nan_to_num(
        np.asarray(image_2d, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    arr_min = float(arr.min())
    if arr_min < 0.0:
        arr = arr - arr_min

    # Use robust upper percentile on nonzero pixels to avoid outlier spikes
    nonzero = arr[arr > 0]
    if nonzero.size > 0:
        high = float(np.percentile(nonzero, 99.8))
        if high <= 1e-6:
            high = float(arr.max())
    else:
        high = 0.0

    if high > 1e-6:
        norm = np.clip(arr / high, 0.0, 1.0)
    else:
        norm = np.zeros_like(arr, dtype=np.float32)

    interp = (
        cv2.INTER_AREA
        if norm.shape[0] > target_size or norm.shape[1] > target_size
        else cv2.INTER_LINEAR
    )
    resized = cv2.resize(norm, (target_size, target_size), interpolation=interp)
    return np.clip(resized, 0.0, 1.0).astype(np.float32)


def prepare_model_input(img_norm: np.ndarray) -> np.ndarray:
    """Expand a normalized (H, W) slice to Keras input shape (1, H, W, 1)."""
    return img_norm.astype(np.float32)[np.newaxis, :, :, np.newaxis]
