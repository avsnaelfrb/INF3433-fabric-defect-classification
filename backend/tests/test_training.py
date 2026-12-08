import cv2
import joblib
import numpy as np
import pytest

from pattern_recognition.core.config import FEATURE_CONFIG
from pattern_recognition.recognition.inference import choose_label, predict
from pattern_recognition.recognition.training import train_and_evaluate


class _StubPipeline:
    def __init__(self, classes, score=None, label=None):
        self.classes_ = classes
        self._score = score
        self._label = label

    def decision_function(self, X):
        return np.array([self._score])

    def predict(self, X):
        return np.array([self._label])


def test_two_stage_rejects_weak_defect_scores():
    features = np.zeros(15)
    defect = _StubPipeline(["hole_defect", "stain_defect"], label="stain_defect")

    weak = _StubPipeline(["defect", "normal"], score=-0.2)
    assert choose_label(weak, defect, features) == "normal"

    confident = _StubPipeline(["defect", "normal"], score=-2.0)
    assert choose_label(confident, defect, features) == "stain_defect"


def _write_image(path, rng, defective: bool) -> None:
    image = rng.integers(90, 160, (96, 96, 3), dtype=np.uint8)
    if defective:
        image[40:56, :, :] = 240
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    path.write_bytes(encoded.tobytes())


def _make_dataset(root, images_per_class: int = 8) -> None:
    rng = np.random.default_rng(42)
    for label in ("normal", "defective"):
        class_dir = root / label
        class_dir.mkdir(parents=True)
        for index in range(images_per_class):
            _write_image(class_dir / f"{index}.png", rng, label == "defective")


def test_training_saves_artifact_and_predicts(tmp_path):
    dataset = tmp_path / "dataset"
    _make_dataset(dataset)
    artifact_path = tmp_path / "pipeline.joblib"
    results_path = tmp_path / "training_results.json"

    results = train_and_evaluate(dataset, artifact_path, results_path)

    assert set(results["variants"]) == {"glcm", "lbp", "combined"}
    assert results["dataset"]["samples"] == 16
    assert results["dataset"]["sublabel_counts"] == {
        "normal": {"normal": 8},
        "defective": {"defective": 8},
    }
    assert results_path.is_file()

    artifact = joblib.load(artifact_path)
    assert set(artifact) >= {
        "pipeline",
        "feature_config",
        "classes",
        "trained_at",
        "metrics",
        "dataset",
    }
    assert artifact["feature_config"] == FEATURE_CONFIG
    assert sorted(artifact["classes"]) == ["defective", "normal"]
    assert hasattr(artifact["pipeline"], "predict")

    ok, encoded = cv2.imencode(
        ".jpg", np.zeros((64, 64, 3), dtype=np.uint8)
    )
    assert ok
    assert predict(artifact, encoded.tobytes()) in {"normal", "defective"}


def test_training_limits_images_per_class(tmp_path):
    dataset = tmp_path / "dataset"
    _make_dataset(dataset, images_per_class=8)

    results = train_and_evaluate(
        dataset,
        tmp_path / "pipeline.joblib",
        tmp_path / "results.json",
        max_per_class=5,
    )

    assert results["dataset"]["available_samples"] == 16
    assert results["dataset"]["max_per_class"] == 5
    assert results["dataset"]["samples"] == 10
    assert results["dataset"]["class_counts"] == {"normal": 5, "defective": 5}


def test_nested_defect_folders_become_classes(tmp_path):
    dataset = tmp_path / "dataset"
    rng = np.random.default_rng(7)

    normal_dir = dataset / "normal"
    normal_dir.mkdir(parents=True)
    for index in range(4):
        _write_image(normal_dir / f"{index}.png", rng, defective=False)

    sublabels = (
        "Hole Defect",
        "Missing Yarn Defect",
        "Needle Mark Defect",
        "Stain Defect",
    )
    for sublabel in sublabels:
        defect_dir = dataset / "defective" / sublabel
        defect_dir.mkdir(parents=True)
        for index in range(4):
            _write_image(defect_dir / f"{index}.png", rng, defective=True)

    artifact_path = tmp_path / "pipeline.joblib"
    results = train_and_evaluate(
        dataset, artifact_path, tmp_path / "results.json"
    )

    assert results["dataset"]["samples"] == 20
    assert results["labels"] == [
        "normal",
        "hole_defect",
        "missing_yarn_defect",
        "needle_mark_defect",
        "stain_defect",
    ]
    assert results["dataset"]["class_counts"] == {
        "normal": 4,
        "hole_defect": 4,
        "missing_yarn_defect": 4,
        "needle_mark_defect": 4,
        "stain_defect": 4,
    }
    assert results["dataset"]["sublabel_counts"] == {
        "normal": {"normal": 4},
        "hole_defect": {"Hole Defect": 4},
        "missing_yarn_defect": {"Missing Yarn Defect": 4},
        "needle_mark_defect": {"Needle Mark Defect": 4},
        "stain_defect": {"Stain Defect": 4},
    }
    assert sorted(joblib.load(artifact_path)["classes"]) == [
        "hole_defect",
        "missing_yarn_defect",
        "needle_mark_defect",
        "normal",
        "stain_defect",
    ]


def test_single_defect_folder_skips_defect_pipeline(tmp_path):
    dataset = tmp_path / "dataset"
    rng = np.random.default_rng(11)
    normal_dir = dataset / "normal"
    normal_dir.mkdir(parents=True)
    hole_dir = dataset / "defective" / "Hole Defect"
    hole_dir.mkdir(parents=True)
    for index in range(4):
        _write_image(normal_dir / f"{index}.png", rng, defective=False)
        _write_image(hole_dir / f"{index}.png", rng, defective=True)

    artifact_path = tmp_path / "pipeline.joblib"
    results = train_and_evaluate(dataset, artifact_path, tmp_path / "results.json")

    assert results["labels"] == ["normal", "hole_defect"]
    artifact = joblib.load(artifact_path)
    assert artifact["defect_pipeline"] is None
    assert artifact["defect_classes"] == ["hole_defect"]

    ok, encoded = cv2.imencode(".jpg", np.zeros((64, 64, 3), dtype=np.uint8))
    assert ok
    assert predict(artifact, encoded.tobytes()) in {"normal", "hole_defect"}


def test_training_fails_clearly_with_too_few_samples(tmp_path):
    dataset = tmp_path / "dataset"
    _make_dataset(dataset, images_per_class=2)

    with pytest.raises(ValueError, match="not enough samples"):
        train_and_evaluate(
            dataset, tmp_path / "pipeline.joblib", tmp_path / "results.json"
        )
