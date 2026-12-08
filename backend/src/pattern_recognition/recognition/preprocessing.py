"""Decode an image and convert it to the grayscale input used by feature extraction."""

from pathlib import Path

import cv2
import numpy as np

from pattern_recognition.core.config import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    IMAGE_SIZE,
    ROI_RATIO,
)

_CLAHE = cv2.createCLAHE(
    clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID_SIZE
)


def center_crop(image: np.ndarray, ratio: float = ROI_RATIO) -> np.ndarray:
    """Center square crop matching the frontend ROI (0.6 * shorter side)."""
    height, width = image.shape[:2]
    size = max(1, round(ratio * min(height, width)))
    top = (height - size) // 2
    left = (width - size) // 2
    return image[top : top + size, left : left + size]


def decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("invalid_frame: could not decode image bytes")
    return image


def preprocess(image: np.ndarray) -> np.ndarray:
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = _CLAHE.apply(gray)
    return cv2.resize(gray, IMAGE_SIZE, interpolation=cv2.INTER_AREA)


def preprocess_bytes(data: bytes) -> np.ndarray:
    return preprocess(decode_image(data))


def preprocess_file(path: Path) -> np.ndarray:
    """Training path: crop the same center ROI the frontend sends at inference."""
    return preprocess(center_crop(decode_image(path.read_bytes())))
