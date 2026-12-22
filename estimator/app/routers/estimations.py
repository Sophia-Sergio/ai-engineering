"""POST /api/v1/estimate: typed parameters in, validated structured estimate out."""

from typing import Literal

import structlog
from fastapi import APIRouter, HTTPException
# LiteLLM maps every provider's errors onto OpenAI-style exceptions.
from instructor.core import InstructorError
from litellm import RateLimitError
from openai import APIError

from app.guardrails.input import InputViolation
from app.schemas import EstimationRequest, EstimationResponse
from app.services import estimation
from app.services.llm_service import AllProvidersFailedError

router = APIRouter()
logger = structlog.get_logger()


def _http_error(exc: Exception) -> HTTPException:
    """The status and message the client sees. Internal details stay in the logs."""
    if isinstance(exc, AllProvidersFailedError):
        if all(isinstance(e, RateLimitError) for e in exc.errors):
            return HTTPException(429, "LLM provider rate limit reached, try again later.")
        return HTTPException(503, "All LLM providers are unavailable.")
    if isinstance(exc, InstructorError):
        return HTTPException(502, "The model could not produce a valid estimation.")
    return HTTPException(502, "LLM provider error.")


@router.post("/estimate", response_model=EstimationResponse)
def estimate(
    request: EstimationRequest, prompt_version: Literal["v1", "v2"] = "v1"
) -> EstimationResponse:
    """Run the estimation pipeline for the parameters of the form."""
    # Lengths and options only: the description is never logged.
    logger.info(
        "estimation_requested",
        project_type=request.project_type.value,
        detail_level=request.detail_level.value,
        output_format=request.output_format.value,
        prompt_version=prompt_version,
        description_chars=len(request.description),
    )
    try:
        return estimation.estimate(request, prompt_version)
    except InputViolation as exc:
        raise HTTPException(400, {"reason": exc.reason, "message": exc.message}) from exc
    except (AllProvidersFailedError, APIError, InstructorError) as exc:
        logger.error("estimation_failed", error_type=type(exc).__name__, error_msg=str(exc)[:300])
        raise _http_error(exc) from exc
