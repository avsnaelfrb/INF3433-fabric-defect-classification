"""Lazy artifact loading, frame prediction, and per-connection smoothing."""

import threading
from collections import Counter, deque

import joblib

from pattern_recognition.core.config import (
    DECISION_MARGIN,
    FEATURE_CONFIG,
    artifact_path,
)
from pattern_recognition.recognition.feature_extraction import extract_features
from pattern_recognition.recognition.preprocessing import preprocess_bytes


class ModelStore:
    """Keeps the artifact in memory and reloads it when the configured path changes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._path = None
        self._artifact: dict | None = None
        self._detail: str | None = None

    def status(self) -> tuple[dict | None, str | None]:
        path = artifact_path()
        with self._lock:
            if path != self._path:
                self._load(path)
            return self._artifact, self._detail

    def _load(self, path) -> None:
        self._path = path
        self._artifact = None
        if not path.is_file():
            self._detail = f"artifact not found: {path}"
            return
        try:
            artifact = joblib.load(path)
        except Exception as exc:  # a corrupt artifact must not take down the API
            self._detail = f"artifact load failed: {exc}"
            return
        if not isinstance(artifact, dict) or "pipeline" not in artifact:
            self._detail = "artifact is not a pipeline dictionary"
            return
        if "defect_pipeline" not in artifact:
            self._detail = "artifact is missing the defect-type pipeline"
            return
        if artifact.get("feature_config") != FEATURE_CONFIG:
            self._detail = "artifact feature config does not match inference config"
            return
        self._artifact = artifact
        self._detail = None


model_store = ModelStore()


def choose_label(
    binary_pipeline,
    defect_pipeline,
    features,
    margin: float = DECISION_MARGIN,
    single_defect: str | None = None,
) -> str:
    """Two-stage call: report a defect only when the binary margin is confident."""
    classes = list(binary_pipeline.classes_)
    # SVM decision_function is positive for classes_[-1]; normalize to "normal".
    sign = 1.0 if classes[-1] == "normal" else -1.0
    normal_score = (
        float(binary_pipeline.decision_function(features.reshape(1, -1))[0]) * sign
    )
    if normal_score > -margin:
        return "normal"
    if defect_pipeline is None:
        return single_defect or "defect"
    return str(defect_pipeline.predict(features.reshape(1, -1))[0])


def predict(artifact: dict, frame: bytes) -> str:
    """Preprocess bytes exactly like training and return the predicted class label."""
    features = extract_features(preprocess_bytes(frame))
    defect_classes = artifact.get("defect_classes") or []
    single = defect_classes[0] if len(defect_classes) == 1 else None
    return choose_label(
        artifact["pipeline"],
        artifact["defect_pipeline"],
        features,
        single_defect=single,
    )


class MajorityVote:
    """Majority vote over the last `window` labels; ties go to the most recent label."""

    def __init__(self, window: int = 5) -> None:
        self._labels: deque[str] = deque(maxlen=window)

    def add(self, label: str) -> str:
        self._labels.append(label)
        counts = Counter(self._labels)
        top = max(counts.values())
        for recent in reversed(self._labels):
            if counts[recent] == top:
                return recent
        return label
