"""Structured LLM calls with provider fallback. Prompts come rendered from app.prompts."""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

import instructor
import litellm
import structlog
from instructor.core import InstructorRetryException
from pydantic import BaseModel, ValidationError
from tenacity import RetryError, Retrying, retry_if_exception_type, stop_after_attempt

from app.config import settings

T = TypeVar("T")
M = TypeVar("M", bound=BaseModel)

logger = structlog.get_logger()

MAX_TOKENS = 4096
BACKOFF_SECONDS = 1.0  # doubled after every timeout retry
VALIDATION_ATTEMPTS = 3  # answers that break the schema are sent back to the model

# Errors that mean "this provider is having problems": rotate to the next one.
SERVER_ERRORS = (
    litellm.InternalServerError,
    litellm.ServiceUnavailableError,
    litellm.BadGatewayError,
    litellm.APIConnectionError,
)


@dataclass
class Completion(Generic[M]):
    result: M
    provider: str
    model: str
    input_tokens: int
    output_tokens: int


class AllProvidersFailedError(Exception):
    """Every configured provider failed with a rotatable error."""

    def __init__(self, errors: list[Exception]):
        self.errors = errors
        super().__init__(
            "All LLM providers failed: " + "; ".join(repr(e) for e in errors)
        )


def _cost_usd(provider: str, tokens_in: int, tokens_out: int) -> float | None:
    """Estimated cost of a call from LiteLLM's price table (None if the model is unknown)."""
    try:
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=settings.llm_model_for(provider),
            prompt_tokens=tokens_in,
            completion_tokens=tokens_out,
        )
    except Exception:
        return None
    return round(prompt_cost + completion_cost, 6)


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 1)


def _log_completed(
    provider: str, model: str, started: float, tokens_in: int, tokens_out: int
) -> None:
    logger.info(
        "llm_call_completed",
        provider=provider,
        model=model,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=_cost_usd(provider, tokens_in, tokens_out),
        latency_ms=_ms(started),
        fallback_used=provider != settings.llm_provider,
    )


def _log_invalid_answer(provider: str, attempt) -> None:
    """Each retry costs a full call, so it must be visible. Field and message only:
    the rejected values may carry the user's text."""
    exc = attempt.outcome.exception()
    if not isinstance(exc, (ValidationError, json.JSONDecodeError)):
        return
    errors = (
        [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
        if isinstance(exc, ValidationError)
        else ["invalid JSON"]
    )
    logger.warning(
        "llm_answer_invalid", provider=provider, attempt=attempt.attempt_number, errors=errors[:5]
    )


def _call_provider(provider: str, system: str, user: str, response_model: type[M]) -> Completion[M]:
    """One provider. Instructor retries invalid answers; provider errors are the policy's job."""
    model = settings.llm_model_for(provider)
    logger.info(
        "llm_call_started",
        provider=provider,
        model=model,
        response_model=response_model.__name__,
        prompt_chars=len(system) + len(user),
    )
    started = time.perf_counter()
    # Native structured outputs: the provider constrains the answer to the schema. Tool
    # calling does not, and small models then often return malformed answers to retry.
    client = instructor.from_litellm(litellm.completion, mode=instructor.Mode.JSON_SCHEMA)
    try:
        result, raw = client.chat.completions.create_with_completion(
            model=model,
            api_key=settings.api_key_for(provider),
            max_tokens=MAX_TOKENS,
            timeout=settings.llm_timeout_seconds,
            num_retries=0,
            response_model=response_model,
            # Only validation problems are retried here, never provider errors.
            max_retries=Retrying(
                stop=stop_after_attempt(VALIDATION_ATTEMPTS),
                retry=retry_if_exception_type((ValidationError, json.JSONDecodeError)),
                after=lambda attempt: _log_invalid_answer(provider, attempt),
            ),
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
    except InstructorRetryException as exc:
        # Instructor wraps provider errors too: unwrap them so the fallback still sees them.
        if exc.__cause__ is None or isinstance(exc.__cause__, RetryError):
            raise
        provider_error = exc.__cause__
    else:
        provider_error = None
    if provider_error is not None:
        # Raised outside the handler: chaining it to its own wrapper would make a cycle.
        raise provider_error
    completion = Completion(
        result=result,
        provider=provider,
        model=raw.model,
        input_tokens=raw.usage.prompt_tokens,  # includes the retried attempts
        output_tokens=raw.usage.completion_tokens,
    )
    _log_completed(provider, completion.model, started, completion.input_tokens, completion.output_tokens)
    return completion


def _run_with_fallback(attempt: Callable[[str], T]) -> T:
    """Run `attempt(provider)` over the provider list applying the error policy.

    - Authentication (and any other non-transient) error: raised as is, since
      trying again or rotating would not fix it.
    - Rate limit (429): rotate to the next provider.
    - Timeout: retry on the same provider with exponential backoff, then rotate.
    - Server / connection error: rotate.

    Every failure is logged with the action taken (retry, rotate or raise).
    """
    providers = [settings.llm_provider]
    if settings.llm_fallback_provider and settings.llm_fallback_provider != providers[0]:
        providers.append(settings.llm_fallback_provider)

    errors: list[Exception] = []
    for index, provider in enumerate(providers):
        next_provider = providers[index + 1] if index + 1 < len(providers) else None
        retries_left = settings.llm_timeout_retries
        backoff = BACKOFF_SECONDS
        attempt_number = 0
        while True:
            attempt_number += 1
            started = time.perf_counter()

            def failed(exc: Exception, action: str, level: str = "warning", **extra) -> None:
                getattr(logger, level)(
                    "llm_call_failed",
                    provider=provider,
                    error_type=type(exc).__name__,
                    error_msg=str(exc)[:300],
                    latency_ms=_ms(started),
                    attempt=attempt_number,
                    action=action,
                    **extra,
                )

            try:
                return attempt(provider)
            except litellm.Timeout as exc:  # before APIConnectionError: it is a subclass
                if retries_left > 0:
                    failed(exc, "retry", wait_s=backoff)
                    retries_left -= 1
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                failed(exc, "rotate" if next_provider else "give_up", next_provider=next_provider)
                errors.append(exc)
                break
            except litellm.RateLimitError as exc:
                failed(exc, "rotate" if next_provider else "give_up", next_provider=next_provider)
                errors.append(exc)
                break
            except SERVER_ERRORS as exc:
                failed(exc, "rotate" if next_provider else "give_up", next_provider=next_provider)
                errors.append(exc)
                break
            except Exception as exc:  # not transient: raised as is
                failed(exc, "raise", level="error")
                raise
    logger.error(
        "all_providers_failed",
        providers=providers,
        error_types=[type(e).__name__ for e in errors],
    )
    raise AllProvidersFailedError(errors)


def generate_structured(system: str, user: str, response_model: type[M]) -> Completion[M]:
    """A validated `response_model` from the primary provider, or the fallback one."""
    return _run_with_fallback(lambda provider: _call_provider(provider, system, user, response_model))
