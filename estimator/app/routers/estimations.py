"""Estimation endpoint: receives a meeting transcription and returns an estimation."""

import json
from collections.abc import Iterator

import structlog
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.sse import EventSourceResponse, format_sse_event
# LiteLLM maps every provider's errors onto OpenAI-style exceptions.
from litellm import RateLimitError
from openai import APIError
from pydantic import BaseModel, Field

from app.services.llm_service import (
    AllProvidersFailedError,
    generate_estimation,
    stream_estimation,
)
from app.services.postprocessing import validate_estimation

router = APIRouter()
logger = structlog.get_logger()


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


def _http_error(exc: Exception) -> HTTPException:
    """Map an LLM failure onto the status code the client should see."""
    if isinstance(exc, AllProvidersFailedError):
        if all(isinstance(e, RateLimitError) for e in exc.errors):
            return HTTPException(
                status_code=429,
                detail="LLM provider rate limit reached, try again later.",
            )
        return HTTPException(status_code=503, detail="All LLM providers are unavailable.")
    return HTTPException(status_code=502, detail=f"LLM provider error: {exc}")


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


def _sse(data, event: str | None = None) -> bytes:
    return format_sse_event(data_str=json.dumps(data), event=event)


def _sse_events(stream) -> Iterator[bytes]:
    """The body of the SSE response: text chunks, then `meta` (or `error`)."""
    try:
        for text in stream:
            yield _sse(text)
    except Exception as exc:  # the 200 status is already sent: report inside the stream
        logger.error("stream_failed", error_type=type(exc).__name__, error_msg=str(exc))
        yield _sse({"message": "The stream was interrupted."}, event="error")
        return
    yield _sse(
        {
            "provider": stream.provider,
            "model": stream.model,
            "input_tokens": stream.input_tokens,
            "output_tokens": stream.output_tokens,
            "finish_reason": stream.finish_reason,
            "truncated": stream.truncated,
            "cache_hit": stream.cache_hit,
            "issues": validate_estimation(stream.text),
        },
        event="meta",
    )


# No response_class here: with it, FastAPI would treat the function as an event
# generator and send the 200 before the stream is opened, so errors could not be 429/503.
@router.post(
    "/estimate/stream",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
def estimate_stream(request: EstimationRequest) -> EventSourceResponse:
    """Same estimation, streamed as Server-Sent Events.

    Unnamed events carry a text chunk (`data` is a JSON string). `meta` arrives
    once at the end with provider, model, tokens, `finish_reason`, `truncated`,
    `cache_hit` and `issues`. `error` arrives if the stream breaks after text has
    already been sent.

    The stream is opened before the response starts, so a failure before the first
    chunk (after the provider fallback) is a normal HTTP error, not a 200.
    """
    try:
        stream = stream_estimation(request.transcription)
    except (AllProvidersFailedError, APIError) as exc:
        raise _http_error(exc) from exc
    return EventSourceResponse(_sse_events(stream))
