from fastapi import APIRouter

from pattern_recognition.recognition.inference import model_store
from pattern_recognition.schemas.api import HealthResponse

router = APIRouter()


@router.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    artifact, detail = model_store.status()
    return HealthResponse(
        model_loaded=artifact is not None,
        classes=sorted(str(label) for label in artifact["classes"]) if artifact else [],
        detail=detail,
    )
