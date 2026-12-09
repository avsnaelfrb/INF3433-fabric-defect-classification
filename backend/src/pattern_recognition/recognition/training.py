"""Train and evaluate GLCM-only, LBP-only, and combined SVM pipelines."""

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pattern_recognition.core.config import FEATURE_CONFIG, dataset_samples
from pattern_recognition.recognition.feature_extraction import (
    GLCM_FEATURE_COUNT,
    LBP_FEATURE_COUNT,
    extract_features,
)
from pattern_recognition.recognition.inference import choose_label
from pattern_recognition.recognition.preprocessing import preprocess_file

VARIANTS = {
    "glcm": slice(0, GLCM_FEATURE_COUNT),
    "lbp": slice(GLCM_FEATURE_COUNT, GLCM_FEATURE_COUNT + LBP_FEATURE_COUNT),
    "combined": slice(0, GLCM_FEATURE_COUNT + LBP_FEATURE_COUNT),
}
DEFAULT_MAX_PER_CLASS = 20


def _limit_per_class(
    samples: list[tuple[Path, str, str]], max_per_class: int | None
) -> list[tuple[Path, str, str]]:
    """Use a deterministic subset of each class; 0/None keeps every image."""
    if not max_per_class or max_per_class <= 0:
        return samples

    grouped: dict[str, list[tuple[Path, str, str]]] = {}
    for sample in samples:
        grouped.setdefault(sample[1], []).append(sample)

    rng = random.Random(42)
    limited: list[tuple[Path, str, str]] = []
    for items in grouped.values():
        if len(items) > max_per_class:
            items = rng.sample(items, max_per_class)
        limited.extend(items)
    return sorted(limited, key=lambda sample: str(sample[0]))


def _pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(C=10, class_weight="balanced")),
        ]
    )


def _metrics(y_true, y_pred, classes: list[str]) -> dict:
    labels = list(classes)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(
                y_true, y_pred, labels=labels, average="macro", zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, y_pred, labels=labels, average="macro", zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_true, y_pred, labels=labels, average="macro", zero_division=0
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=labels
        ).tolist(),
        "labels": labels,
    }


def train_and_evaluate(
    dataset_dir: Path,
    artifact_path: Path,
    results_path: Path,
    max_per_class: int | None = DEFAULT_MAX_PER_CLASS,
) -> dict:
    all_samples = dataset_samples(dataset_dir)
    if not all_samples:
        raise ValueError(
            f"no images found in {dataset_dir}; expected "
            f"{dataset_dir}/normal/ and {dataset_dir}/defective/"
        )
    samples = _limit_per_class(all_samples, max_per_class)

    y = np.array([label for _, label, _ in samples])
    present = {label for _, label, _ in samples}
    classes = (["normal"] if "normal" in present else []) + sorted(
        present - {"normal"}
    )
    if len(classes) < 2:
        raise ValueError(
            f"need at least two classes, found {classes}; expected "
            f"{dataset_dir}/normal/ and {dataset_dir}/defective/<defect>/"
        )

    class_counts = {label: int((y == label).sum()) for label in classes}
    sublabel_counts: dict[str, dict[str, int]] = {label: {} for label in classes}
    for _, label, sublabel in samples:
        sublabel_counts[label][sublabel] = (
            sublabel_counts[label].get(sublabel, 0) + 1
        )
    too_few = [label for label, count in class_counts.items() if count < 4]
    if too_few:
        raise ValueError(
            f"not enough samples for a stratified train/test split: "
            f"{class_counts}. Need at least 4 images per class."
        )

    X = np.array(
        [extract_features(preprocess_file(path)) for path, _, _ in samples],
        dtype=np.float64,
    )

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
    except ValueError as exc:
        raise ValueError(
            f"not enough samples for a stratified train/test split: {class_counts}. "
            f"{exc}"
        ) from exc

    trained_at = datetime.now(timezone.utc).isoformat()
    results = {
        "trained_at": trained_at,
        "labels": classes,
        "metrics_average": "macro",
        "dataset": {
            "path": str(dataset_dir),
            "available_samples": len(all_samples),
            "max_per_class": max_per_class,
            "samples": len(samples),
            "class_counts": class_counts,
            "sublabel_counts": sublabel_counts,
            "train_samples": len(y_train),
            "test_samples": len(y_test),
        },
        "feature_config": FEATURE_CONFIG,
        "variants": {},
    }

    combined_pipeline: Pipeline | None = None
    for name, columns in VARIANTS.items():
        pipeline = _pipeline()
        pipeline.fit(X_train[:, columns], y_train)
        y_pred = pipeline.predict(X_test[:, columns])
        results["variants"][name] = _metrics(y_test, y_pred, classes)
        if name == "combined":
            combined_pipeline = pipeline

    # Two-stage classifier: a deliberate "normal" gate, then defect type.
    columns = VARIANTS["combined"]
    X_train_combined = X_train[:, columns]
    X_test_combined = X_test[:, columns]
    defect_labels = [label for label in classes if label != "normal"]
    binary_pipeline = _pipeline().fit(
        X_train_combined, np.where(y_train == "normal", "normal", "defect")
    )
    is_defect = y_train != "normal"
    defect_pipeline = (
        _pipeline().fit(X_train_combined[is_defect], y_train[is_defect])
        if len(defect_labels) >= 2
        else None
    )
    single_defect = defect_labels[0] if len(defect_labels) == 1 else None
    two_stage_pred = np.array(
        [
            choose_label(binary_pipeline, defect_pipeline, row, single_defect=single_defect)
            for row in X_test_combined
        ]
    )
    results["two_stage"] = _metrics(y_test, two_stage_pred, classes)

    artifact = {
        "pipeline": binary_pipeline,
        "defect_pipeline": defect_pipeline,
        "feature_config": FEATURE_CONFIG,
        "classes": [str(label) for label in classes],
        "defect_classes": [str(label) for label in defect_labels],
        "trained_at": trained_at,
        "metrics": results["variants"]["combined"],
        "two_stage_metrics": results["two_stage"],
        "dataset": results["dataset"],
    }

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_path)
    results_path.write_text(json.dumps(results, indent=2) + "\n")
    return results
