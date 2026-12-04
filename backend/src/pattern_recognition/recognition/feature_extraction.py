"""GLCM and LBP texture features, using the single shared config in core.config."""

import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from pattern_recognition.core.config import (
    GLCM_ANGLES,
    GLCM_DISTANCES,
    GLCM_LEVELS,
    GLCM_PROPERTIES,
    LBP_BINS,
    LBP_METHOD,
    LBP_P,
    LBP_R,
)

FEATURE_NAMES = [
    f"glcm_{prop}" for prop in GLCM_PROPERTIES
] + [f"lbp_{code}" for code in range(LBP_BINS)]


def glcm_features(gray: np.ndarray) -> np.ndarray:
    matrix = graycomatrix(
        gray,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )
    return np.array(
        [float(np.mean(graycoprops(matrix, prop))) for prop in GLCM_PROPERTIES],
        dtype=np.float64,
    )


def lbp_features(gray: np.ndarray) -> np.ndarray:
    codes = local_binary_pattern(gray, P=LBP_P, R=LBP_R, method=LBP_METHOD)
    hist, _ = np.histogram(codes, bins=LBP_BINS, range=(0, LBP_BINS))
    total = hist.sum()
    if total == 0:
        return hist.astype(np.float64)
    return hist.astype(np.float64) / total


def extract_features(gray: np.ndarray) -> np.ndarray:
    """Return the 15-value vector: 5 mean GLCM properties + 10 LBP histogram bins."""
    return np.concatenate((glcm_features(gray), lbp_features(gray)))
