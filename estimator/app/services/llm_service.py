"""LLM call for the CAG architecture. The messages come rendered from app.prompts."""

import itertools
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TypeVar

import litellm
import structlog

from app.config import settings
from app.schemas import OutputFormat
from app.services.cache import cache_key, get_cache, safe_get, safe_set
from app.services.postprocessing import validate_estimation

T = TypeVar("T")

logger = structlog.get_logger()

MAX_TOKENS = 2048
BACKOFF_SECONDS = 1.0  # doubled after every timeout retry

# Errors that mean "this provider is having problems": rotate to the next one.
SERVER_ERRORS = (
    litellm.InternalServerError,
    litellm.ServiceUnavailableError,
    litellm.BadGatewayError,
    litellm.APIConnectionError,
)

@dataclass
class EstimationResult:
    estimation: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    issues: list[str] = field(default_factory=list)
    finish_reason: str | None = None
    cache_hit: bool = False


def _messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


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
    provider: str,
    model: str,
    started: float,
    tokens_in: int,
    tokens_out: int,
    finish_reason: str | None,
    stream: bool,
    **extra,
) -> None:
    logger.info(
        "llm_call_completed",
        provider=provider,
        model=model,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=_cost_usd(provider, tokens_in, tokens_out),
        latency_ms=_ms(started),
        finish_reason=finish_reason,
        cache_hit=False,
        fallback_used=provider != settings.llm_provider,
        stream=stream,
        **extra,
    )


def _call_provider(
    provider: str, system: str, user: str, output_format: OutputFormat
) -> EstimationResult:
    """One attempt against one provider (no retries: the policy lives above)."""
    logger.info(
        "llm_call_started",
        provider=provider,
        model=settings.llm_model_for(provider),
        stream=False,
        prompt_chars=len(system) + len(user),
    )
    started = time.perf_counter()
    response = litellm.completion(
        model=settings.llm_model_for(provider),
        api_key=settings.api_key_for(provider),
        max_tokens=MAX_TOKENS,
        timeout=settings.llm_timeout_seconds,
        num_retries=0,
        messages=_messages(system, user),
    )
    text = response.choices[0].message.content or ""
    result = EstimationResult(
        estimation=text,
        model=response.model,
        provider=provider,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
        issues=validate_estimation(text, output_format),
        finish_reason=response.choices[0].finish_reason,
    )
    _log_completed(
        provider,
        result.model,
        started,
        result.input_tokens,
        result.output_tokens,
        result.finish_reason,
        stream=False,
        issues=len(result.issues),
    )
    return result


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


def _cache_lookup(system: str, user: str) -> tuple[str, dict | None]:
    """The cache key for these messages and what is stored under it, if anything.

    The key uses the primary provider's model: a cached answer is reused even if it
    was originally produced by the fallback provider.
    """
    key = cache_key(
        user,
        settings.llm_model_for(settings.llm_provider),
        system,
    )
    cached = safe_get(get_cache(), key)
    if settings.cache_enabled:
        logger.info("cache_lookup", hit=cached is not None, key=key[:16])
    return key, cached


def _cacheable(issues: list[str], finish_reason: str | None) -> bool:
    """Only complete, coherent answers are worth reusing."""
    return not issues and finish_reason != "length"


def _store(key: str, text: str, provider: str, model: str) -> None:
    cache = get_cache()
    if cache is None:
        return
    safe_set(cache, key, {"estimation": text, "provider": provider, "model": model})
    logger.info("cache_stored", key=key[:16], ttl_seconds=settings.cache_ttl_seconds)


def _store_if_cacheable(
    key: str, text: str, provider: str, model: str, issues: list[str], finish_reason: str | None
) -> None:
    if _cacheable(issues, finish_reason):
        _store(key, text, provider, model)
    elif get_cache() is not None:
        logger.info(
            "cache_skipped",
            reason="truncated" if finish_reason == "length" else "issues",
            issues=len(issues),
        )


def _log_cache_hit(cached: dict, started: float, stream: bool) -> None:
    logger.info(
        "llm_call_completed",
        provider=cached["provider"],
        model=cached["model"],
        tokens_in=0,
        tokens_out=0,
        cost_usd=0.0,
        latency_ms=_ms(started),
        finish_reason="stop",
        cache_hit=True,
        fallback_used=False,
        stream=stream,
    )


def generate_estimation(
    system: str, user: str, output_format: OutputFormat = OutputFormat.LINE_ITEMS
) -> EstimationResult:
    """Return the cached estimation if there is one, otherwise ask the LLM.

    The LLM call goes to the primary provider, rotating to the fallback one when
    it makes sense. A cache hit costs no tokens.
    """
    started = time.perf_counter()
    key, cached = _cache_lookup(system, user)
    if cached:
        _log_cache_hit(cached, started, stream=False)
        return EstimationResult(
            estimation=cached["estimation"],
            model=cached["model"],
            provider=cached["provider"],
            input_tokens=0,
            output_tokens=0,
            cache_hit=True,
        )
    result = _run_with_fallback(
        lambda provider: _call_provider(provider, system, user, output_format)
    )
    _store_if_cacheable(
        key, result.estimation, result.provider, result.model, result.issues, result.finish_reason
    )
    return result


class EstimationStream:
    """Estimation being generated: iterate it to receive the text chunk by chunk.

    `provider` and `model` are known as soon as the stream opens. Token counts
    and `finish_reason` are filled in once the iteration has finished.
    """

    def __init__(
        self, provider: str, model: str, first_chunk, chunks, started: float | None = None,
        first_chunk_ms: float | None = None,
    ):
        self.provider = provider
        self.model = model
        self.input_tokens = 0
        self.output_tokens = 0
        self.finish_reason: str | None = None
        self.cache_hit = False
        self.text = ""  # the whole answer, available once the iteration has finished
        self.on_complete: Callable[["EstimationStream"], None] | None = None
        self._first_chunk = first_chunk
        self._chunks = chunks
        self._started = started if started is not None else time.perf_counter()
        self._first_chunk_ms = first_chunk_ms

    @property
    def truncated(self) -> bool:
        """True when the model stopped because it hit the output token limit."""
        return self.finish_reason == "length"

    def __iter__(self) -> Iterator[str]:
        parts: list[str] = []
        for chunk in itertools.chain([self._first_chunk], self._chunks):
            usage = getattr(chunk, "usage", None)
            if usage:
                self.input_tokens = usage.prompt_tokens
                self.output_tokens = usage.completion_tokens
            if not chunk.choices:  # final usage-only chunk
                continue
            choice = chunk.choices[0]
            if choice.finish_reason:
                self.finish_reason = choice.finish_reason
            if choice.delta.content:
                parts.append(choice.delta.content)
                yield choice.delta.content
        self.text = "".join(parts)
        _log_completed(
            self.provider,
            self.model,
            self._started,
            self.input_tokens,
            self.output_tokens,
            self.finish_reason,
            stream=True,
            first_chunk_ms=self._first_chunk_ms,
        )
        if self.on_complete:  # only reached if the stream was read to the end
            self.on_complete(self)


class CachedStream:
    """Same interface as EstimationStream, served from the cache: no LLM call."""

    input_tokens = 0
    output_tokens = 0
    finish_reason = "stop"
    truncated = False
    cache_hit = True

    def __init__(self, cached: dict):
        self.provider = cached["provider"]
        self.model = cached["model"]
        self.text = cached["estimation"]

    def __iter__(self) -> Iterator[str]:
        yield self.text


def _open_stream(provider: str, system: str, user: str) -> EstimationStream:
    """Open a streaming call and wait for its first chunk, so connection, auth and
    rate limit errors surface here, where the fallback policy can still react."""
    logger.info(
        "llm_call_started",
        provider=provider,
        model=settings.llm_model_for(provider),
        stream=True,
        prompt_chars=len(system) + len(user),
    )
    started = time.perf_counter()
    response = litellm.completion(
        model=settings.llm_model_for(provider),
        api_key=settings.api_key_for(provider),
        max_tokens=MAX_TOKENS,
        timeout=settings.llm_timeout_seconds,
        num_retries=0,
        stream=True,
        stream_options={"include_usage": True},
        messages=_messages(system, user),
    )
    chunks = iter(response)
    first = next(chunks)
    return EstimationStream(
        provider, first.model, first, chunks, started=started, first_chunk_ms=_ms(started)
    )


def stream_estimation(
    system: str, user: str, output_format: OutputFormat = OutputFormat.LINE_ITEMS
) -> EstimationStream:
    """Like generate_estimation, but returns a stream of text chunks.

    The fallback policy only applies until the first chunk arrives. Once text
    has reached the user, a failure in the middle of the stream is raised. A cache
    hit comes back as a stream with the whole answer in one piece; a miss is
    stored once the stream has been read to the end.
    """
    started = time.perf_counter()
    key, cached = _cache_lookup(system, user)
    if cached:
        _log_cache_hit(cached, started, stream=True)
        return CachedStream(cached)

    stream = _run_with_fallback(lambda provider: _open_stream(provider, system, user))

    def store_when_complete(done: EstimationStream) -> None:
        _store_if_cacheable(
            key, done.text, done.provider, done.model,
            validate_estimation(done.text, output_format), done.finish_reason,
        )

    stream.on_complete = store_when_complete
    return stream
