from datetime import datetime

import cv2
import numpy as np
from fastapi.testclient import TestClient

from pattern_recognition.main import app
from pattern_recognition.recognition.inference import MajorityVote


def _jpeg_bytes() -> bytes:
    image = np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def test_health_reports_no_model(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "PATTERN_RECOGNITION_ARTIFACT_PATH", str(tmp_path / "missing.joblib")
    )

    response = TestClient(app).get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is False
    assert payload["classes"] == []
    assert isinstance(payload["detail"], str)


def test_cors_allows_any_local_dev_port():
    response = TestClient(app).get(
        "/api/health", headers={"Origin": "http://localhost:5174"}
    )

    assert response.headers["access-control-allow-origin"] == "http://localhost:5174"


def test_cors_rejects_remote_origin():
    response = TestClient(app).get(
        "/api/health", headers={"Origin": "http://example.com"}
    )

    assert "access-control-allow-origin" not in response.headers


def test_websocket_no_model_prediction(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "PATTERN_RECOGNITION_ARTIFACT_PATH", str(tmp_path / "missing.joblib")
    )

    with TestClient(app).websocket_connect("/api/ws/live") as websocket:
        websocket.send_bytes(_jpeg_bytes())
        payload = websocket.receive_json()

    assert set(payload) == {
        "type",
        "label",
        "smoothed_label",
        "timestamp",
        "processing_ms",
        "model_available",
        "error",
    }
    assert payload["type"] == "prediction"
    assert payload["label"] is None
    assert payload["smoothed_label"] is None
    assert payload["model_available"] is False
    assert payload["error"] == "model_not_loaded"
    assert isinstance(payload["processing_ms"], (int, float))
    datetime.fromisoformat(payload["timestamp"])


def test_websocket_malformed_frame(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "PATTERN_RECOGNITION_ARTIFACT_PATH", str(tmp_path / "missing.joblib")
    )

    with TestClient(app).websocket_connect("/api/ws/live") as websocket:
        websocket.send_bytes(b"not an image")
        payload = websocket.receive_json()

    assert payload["type"] == "error"
    assert "invalid_frame" in payload["error"]
    datetime.fromisoformat(payload["timestamp"])


def test_majority_vote_window_and_tie_break():
    vote = MajorityVote(window=5)

    for label in ["normal", "normal", "defective", "defective", "normal"]:
        smoothed = vote.add(label)
    assert smoothed == "normal"

    tie = MajorityVote(window=5)
    assert tie.add("normal") == "normal"
    assert tie.add("defective") == "defective"
