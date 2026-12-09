import cv2
import numpy as np
import pytest

from pattern_recognition.recognition.feature_extraction import (
    extract_features,
    glcm_features,
    lbp_features,
)
from pattern_recognition.recognition.preprocessing import center_crop, preprocess_bytes


def _gray_image() -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, (256, 256), dtype=np.uint8)


def test_feature_dimensions_and_finite_values():
    gray = _gray_image()

    glcm = glcm_features(gray)
    lbp = lbp_features(gray)
    combined = extract_features(gray)

    assert glcm.shape == (10,)
    assert lbp.shape == (20,)
    assert combined.shape == (30,)
    assert np.isfinite(combined).all()
    np.testing.assert_allclose([lbp[:10].sum(), lbp[10:].sum()], [1.0, 1.0])
    np.testing.assert_allclose(combined, np.concatenate((glcm, lbp)))


def test_features_are_deterministic():
    gray = _gray_image()

    first = extract_features(gray)
    second = extract_features(gray)

    np.testing.assert_array_equal(first, second)


def test_preprocess_decodes_color_image_to_grayscale_and_resizes():
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    image[:, :80] = (0, 0, 255)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok

    gray = preprocess_bytes(encoded.tobytes())

    assert gray.shape == (256, 256)
    assert gray.dtype == np.uint8


def test_center_crop_matches_frontend_roi():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[20:80, 70:130] = 1  # exactly the expected 60x60 center square

    crop = center_crop(image)

    assert crop.shape == (60, 60, 3)
    assert (crop == 1).all()


def test_preprocess_rejects_undecodable_bytes():
    with pytest.raises(ValueError, match="invalid_frame"):
        preprocess_bytes(b"not an image")
