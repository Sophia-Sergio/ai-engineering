"""Estimation endpoint: receives a meeting transcription and returns an estimation."""

from fastapi import APIRouter, HTTPException
# LiteLLM maps every provider's errors onto OpenAI-style exceptions.
from litellm import RateLimitError
from openai import APIError
from pydantic import BaseModel, Field

from app.services.llm_service import AllProvidersFailedError, generate_estimation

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
    cache_hit: bool = Field(
        default=False,
        description="True si la estimación salió de la caché y no se llamó al LLM.",
    )
    issues: list[str] = Field(
        default_factory=list,
        description="Incoherencias detectadas en la estimación; vacío si es coherente.",
    )


@router.post("/estimate", response_model=EstimationResponse)
def estimate(request: EstimationRequest) -> EstimationResponse:
    """Generate a project estimation from a meeting transcription."""
    try:
        result = generate_estimation(request.transcription)
    except AllProvidersFailedError as exc:
        if all(isinstance(e, RateLimitError) for e in exc.errors):
            raise HTTPException(
                status_code=429,
                detail="LLM provider rate limit reached, try again later.",
            ) from exc
        raise HTTPException(
            status_code=503, detail="All LLM providers are unavailable."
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
        cache_hit=result.cache_hit,
    )
