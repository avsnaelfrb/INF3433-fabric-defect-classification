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
    LBP_RADII,
)

# GLCM keeps one value per distance (averaged over angles) so the two scales are
# not blurred together; LBP keeps a histogram per radius.
GLCM_FEATURE_COUNT = len(GLCM_PROPERTIES) * len(GLCM_DISTANCES)
LBP_FEATURE_COUNT = LBP_BINS * len(LBP_RADII)

FEATURE_NAMES = [
    f"glcm_{prop}_d{distance}"
    for distance in GLCM_DISTANCES
    for prop in GLCM_PROPERTIES
] + [
    f"lbp_r{radius}_{code}"
    for radius in LBP_RADII
    for code in range(LBP_BINS)
]


def glcm_features(gray: np.ndarray) -> np.ndarray:
    matrix = graycomatrix(
        gray,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )
    per_property = [graycoprops(matrix, prop).mean(axis=1) for prop in GLCM_PROPERTIES]
    # (distance, property), raveled to match FEATURE_NAMES order.
    return np.stack(per_property, axis=1).ravel().astype(np.float64)


def lbp_features(gray: np.ndarray) -> np.ndarray:
    histograms = []
    for radius in LBP_RADII:
        codes = local_binary_pattern(gray, P=LBP_P, R=radius, method=LBP_METHOD)
        hist, _ = np.histogram(codes, bins=LBP_BINS, range=(0, LBP_BINS))
        total = hist.sum()
        histograms.append(hist / total if total else hist.astype(np.float64))
    return np.concatenate(histograms)


def extract_features(gray: np.ndarray) -> np.ndarray:
    """Return the 30-value vector: 5 GLCM props x 2 distances + 10 LBP bins x 2 radii."""
    return np.concatenate((glcm_features(gray), lbp_features(gray)))
