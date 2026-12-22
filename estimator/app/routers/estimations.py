"""Estimation endpoints: take typed project parameters and return an estimation."""

import json
from collections.abc import Iterator

import structlog
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.sse import EventSourceResponse, format_sse_event
# LiteLLM maps every provider's errors onto OpenAI-style exceptions.
from litellm import RateLimitError
from openai import APIError

from app.prompts.loader import render_estimation_prompt
from app.schemas import EstimationRequest, EstimationResponse, OutputFormat
from app.services.llm_service import (
    AllProvidersFailedError,
    generate_estimation,
    stream_estimation,
)
from app.services.postprocessing import validate_estimation

router = APIRouter()
logger = structlog.get_logger()

PROMPT_VERSION = "v1"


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
    """Generate a project estimation from the parameters of the form."""
    system, user = render_estimation_prompt(request, PROMPT_VERSION)
    try:
        result = generate_estimation(system, user, request.output_format)
    except (AllProvidersFailedError, APIError) as exc:
        raise _http_error(exc) from exc
    return EstimationResponse(
        text=result.estimation,
        prompt_version=PROMPT_VERSION,
        truncated=result.finish_reason == "length",
        model=result.model,
        provider=result.provider,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        issues=result.issues,
        cache_hit=result.cache_hit,
    )


def _sse(data, event: str | None = None) -> bytes:
    return format_sse_event(data_str=json.dumps(data), event=event)


def _sse_events(stream, output_format: OutputFormat) -> Iterator[bytes]:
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
            "prompt_version": PROMPT_VERSION,
            "provider": stream.provider,
            "model": stream.model,
            "input_tokens": stream.input_tokens,
            "output_tokens": stream.output_tokens,
            "finish_reason": stream.finish_reason,
            "truncated": stream.truncated,
            "cache_hit": stream.cache_hit,
            "issues": validate_estimation(stream.text, output_format),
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
    system, user = render_estimation_prompt(request, PROMPT_VERSION)
    try:
        stream = stream_estimation(system, user, request.output_format)
    except (AllProvidersFailedError, APIError) as exc:
        raise _http_error(exc) from exc
    return EventSourceResponse(_sse_events(stream, request.output_format))
