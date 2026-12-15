"""Estimation endpoint: receives a meeting transcription and returns an estimation."""

from anthropic import APIError, RateLimitError
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.llm_service import generate_estimation

router = APIRouter()


class EstimationRequest(BaseModel):
    transcription: str = Field(
        min_length=1,
        description="Transcripción de la reunión con el cliente.",
    )


class EstimationResponse(BaseModel):
    estimation: str = Field(description="Estimación generada por el LLM.")
    model: str = Field(description="Modelo que generó la estimación.")
    provider: str = Field(description="Proveedor del LLM (openai o anthropic).")
    input_tokens: int = Field(description="Tokens de entrada consumidos.")
    output_tokens: int = Field(description="Tokens de salida generados.")
    issues: list[str] = Field(
        default_factory=list,
        description="Incoherencias detectadas en la estimación; vacío si es coherente.",
    )


@router.post("/estimate", response_model=EstimationResponse)
def estimate(request: EstimationRequest) -> EstimationResponse:
    """Generate a project estimation from a meeting transcription."""
    try:
        result = generate_estimation(request.transcription)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except RateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="LLM provider rate limit reached, try again later.",
        ) from exc
    except APIError as exc:
        raise HTTPException(
            status_code=502, detail=f"LLM provider error: {exc}"
        ) from exc
    return EstimationResponse(
        estimation=result.estimation,
        model=result.model,
        provider=result.provider,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        issues=result.issues,
    )
