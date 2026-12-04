"""Decode an image and convert it to the grayscale input used by feature extraction."""

from pathlib import Path

import cv2
import numpy as np

from pattern_recognition.core.config import IMAGE_SIZE


def decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("invalid_frame: could not decode image bytes")
    return image


def preprocess(image: np.ndarray) -> np.ndarray:
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, IMAGE_SIZE, interpolation=cv2.INTER_AREA)


def preprocess_bytes(data: bytes) -> np.ndarray:
    return preprocess(decode_image(data))


def preprocess_file(path: Path) -> np.ndarray:
    return preprocess_bytes(path.read_bytes())
