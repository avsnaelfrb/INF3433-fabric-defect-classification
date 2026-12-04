import time
from datetime import datetime, timezone

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from pattern_recognition.recognition.inference import (
    MajorityVote,
    model_store,
    predict,
)
from pattern_recognition.recognition.preprocessing import preprocess_bytes
from pattern_recognition.schemas.api import ErrorMessage, PredictionMessage

router = APIRouter()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@router.websocket("/api/ws/live")
async def live(websocket: WebSocket) -> None:
    await websocket.accept()
    smoother = MajorityVote()
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            frame = message.get("bytes")
            if frame is None:
                await websocket.send_json(
                    ErrorMessage(
                        error="expected a binary image frame", timestamp=_utc_now()
                    ).model_dump()
                )
                continue

            started = time.perf_counter()
            artifact, _ = model_store.status()
            try:
                if artifact is None:
                    # Still decode so malformed frames get a clear error without a model.
                    await run_in_threadpool(preprocess_bytes, frame)
                    label = None
                    error = "model_not_loaded"
                else:
                    label = await run_in_threadpool(predict, artifact, frame)
                    error = None
            except Exception as exc:  # malformed frame, not a server failure
                await websocket.send_json(
                    ErrorMessage(
                        error=str(exc) or "invalid_frame", timestamp=_utc_now()
                    ).model_dump()
                )
                continue

            await websocket.send_json(
                PredictionMessage(
                    label=label,
                    smoothed_label=smoother.add(label) if label else None,
                    timestamp=_utc_now(),
                    processing_ms=round((time.perf_counter() - started) * 1000, 2),
                    model_available=artifact is not None,
                    error=error,
                ).model_dump()
            )
    except WebSocketDisconnect:
        return
