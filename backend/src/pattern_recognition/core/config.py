"""Paths, environment overrides, and the shared feature configuration."""

import math
import os
import re
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[3]
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp"})
IMAGE_SIZE = (256, 256)
# The frontend sends a centered square of 0.6 * the shorter side; training crops
# the same region so both sides see identical framing.
ROI_RATIO = 0.6
# CLAHE reduces lighting/contrast mismatch (dataset vs webcam).
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
# A defect label is only reported when the binary normal/defect SVM score is
# below -DECISION_MARGIN; weaker calls fall back to "normal". 0.4 keeps normal
# recall at 0.78 while still catching ~66% of defects (higher = fewer false alarms).
DECISION_MARGIN = 0.4

GLCM_LEVELS = 256
GLCM_DISTANCES = [1, 3]
GLCM_ANGLES = [0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4]
GLCM_PROPERTIES = (
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
)

LBP_P = 8
# Two radii: R=1 matches fine weave detail, R=2 is closer to the coarser texture
# the webcam sees when the fabric sits farther from the lens.
LBP_RADII = [1, 2]
LBP_METHOD = "uniform"
LBP_BINS = LBP_P + 2  # uniform LBP with P=8 produces codes 0..9

FEATURE_CONFIG = {
    "image_size": list(IMAGE_SIZE),
    "roi_ratio": ROI_RATIO,
    "clahe": {
        "clip_limit": CLAHE_CLIP_LIMIT,
        "tile_grid_size": list(CLAHE_TILE_GRID_SIZE),
    },
    "glcm": {
        "levels": GLCM_LEVELS,
        "distances": GLCM_DISTANCES,
        "angles": GLCM_ANGLES,
        "symmetric": True,
        "normed": True,
        "properties": list(GLCM_PROPERTIES),
        "aggregation": "mean_over_angles",
    },
    "lbp": {
        "P": LBP_P,
        "R": LBP_RADII,
        "method": LBP_METHOD,
        "bins": LBP_BINS,
        "normalization": "histogram",
    },
}


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


def dataset_dir() -> Path:
    return _env_path("PATTERN_RECOGNITION_DATASET_DIR", BACKEND_DIR / "datasets")


def artifact_path() -> Path:
    return _env_path(
        "PATTERN_RECOGNITION_ARTIFACT_PATH",
        BACKEND_DIR / "artifacts" / "pattern_recognition_pipeline.joblib",
    )


def results_path() -> Path:
    return _env_path(
        "PATTERN_RECOGNITION_RESULTS_PATH",
        BACKEND_DIR / "artifacts" / "training_results.json",
    )


def features_path() -> Path:
    return _env_path(
        "PATTERN_RECOGNITION_FEATURES_PATH",
        BACKEND_DIR / "artifacts" / "features.csv",
    )


def _slug_label(name: str) -> str:
    """Turn a defect folder name into a stable class key, e.g. 'Hole Defect' -> 'hole_defect'."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def dataset_samples(root: Path | None = None) -> list[tuple[Path, str, str]]:
    """Return (path, class label, sublabel) for the dataset.

    `normal` images are one class. Each immediate subdirectory of `defective`
    becomes its own class, slugified (e.g. "Hole Defect" -> "hole_defect").
    Flat images directly under `defective` stay in a generic "defective" class.
    The sublabel keeps the full relative folder path for analysis.
    """
    root = root or dataset_dir()
    samples: list[tuple[Path, str, str]] = []

    normal_dir = root / "normal"
    if normal_dir.is_dir():
        for path in sorted(normal_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                parent = path.parent.relative_to(normal_dir).as_posix()
                samples.append((path, "normal", "normal" if parent == "." else parent))

    defective_dir = root / "defective"
    if defective_dir.is_dir():
        for path in sorted(defective_dir.rglob("*")):
            if not (path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES):
                continue
            parent = path.parent.relative_to(defective_dir).as_posix()
            if parent == ".":
                label, sublabel = "defective", "defective"
            else:
                label = _slug_label(parent.split("/", 1)[0])
                sublabel = parent
            samples.append((path, label, sublabel))

    return samples
