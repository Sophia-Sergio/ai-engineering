"""LLM call for the CAG architecture: static examples travel in every prompt."""

import itertools
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TypeVar

import litellm

from app.config import settings
from app.context.examples import ESTIMATION_EXAMPLES
from app.context.preprocessing import prepare_example
from app.services.cache import cache_key, get_cache, safe_get, safe_set
from app.services.postprocessing import validate_estimation

T = TypeVar("T")

MAX_TOKENS = 2048
BACKOFF_SECONDS = 1.0  # doubled after every timeout retry

# Errors that mean "this provider is having problems": rotate to the next one.
SERVER_ERRORS = (
    litellm.InternalServerError,
    litellm.ServiceUnavailableError,
    litellm.BadGatewayError,
    litellm.APIConnectionError,
)

SYSTEM_INSTRUCTIONS = """\
Eres un estimador de software experto. Tu trabajo es generar estimaciones \
para proyectos de software a partir de la transcripción de una reunión con \
un cliente.

Usa como referencia las estimaciones previas que aparecen más abajo: \
mantén su formato (desglose de tareas con horas, total, equipo recomendado y \
duración estimada) y calibra las horas con proyectos de alcance similar. \
Sigue las reglas que aparecen junto a la transcripción.
"""

# Specific rules go next to the transcription (end of the context), where the
# model pays the most attention, instead of in the system prompt.
RULES = """\
Reglas:
- Responde en el mismo idioma que la transcripción.
- Si falta información importante, indica tus supuestos de forma explícita.
"""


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


def prepared_examples() -> list[dict]:
    """The static CAG examples after preprocessing, as they reach the prompt."""
    return [prepare_example(ex) for ex in ESTIMATION_EXAMPLES]


def build_system_prompt() -> str:
    """System instructions plus the cleaned static examples (the CAG context)."""
    prepared = prepared_examples()
    examples = "\n\n".join(
        f"### Ejemplo {i}\n\n"
        f"**Resumen de la reunión:**\n{ex['meeting_summary']}\n\n"
        f"**Estimación:**\n{ex['estimation']}"
        for i, ex in enumerate(prepared, start=1)
    )
    return f"{SYSTEM_INSTRUCTIONS}\n## Estimaciones previas de referencia\n\n{examples}"


def build_user_message(transcription: str) -> str:
    """Rules followed by the meeting transcription (the last thing the model reads)."""
    return f"{RULES}\n## Transcripción de la reunión\n\n{transcription}"


class AllProvidersFailedError(Exception):
    """Every configured provider failed with a rotatable error."""

    def __init__(self, errors: list[Exception]):
        self.errors = errors
        super().__init__(
            "All LLM providers failed: " + "; ".join(repr(e) for e in errors)
        )


def _call_provider(provider: str, transcription: str) -> EstimationResult:
    """One attempt against one provider (no retries: the policy lives above)."""
    response = litellm.completion(
        model=settings.llm_model_for(provider),
        api_key=settings.api_key_for(provider),
        max_tokens=MAX_TOKENS,
        timeout=settings.llm_timeout_seconds,
        num_retries=0,
        messages=[
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": build_user_message(transcription)},
        ],
    )
    text = response.choices[0].message.content or ""
    return EstimationResult(
        estimation=text,
        model=response.model,
        provider=provider,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
        issues=validate_estimation(text),
        finish_reason=response.choices[0].finish_reason,
    )


def _run_with_fallback(attempt: Callable[[str], T]) -> T:
    """Run `attempt(provider)` over the provider list applying the error policy.

    - Authentication (and any other non-transient) error: raised as is, since
      trying again or rotating would not fix it.
    - Rate limit (429): rotate to the next provider.
    - Timeout: retry on the same provider with exponential backoff, then rotate.
    - Server / connection error: rotate.
    """
    providers = [settings.llm_provider]
    if settings.llm_fallback_provider and settings.llm_fallback_provider != providers[0]:
        providers.append(settings.llm_fallback_provider)

    errors: list[Exception] = []
    for provider in providers:
        retries_left = settings.llm_timeout_retries
        backoff = BACKOFF_SECONDS
        while True:
            try:
                return attempt(provider)
            except litellm.Timeout as exc:  # before APIConnectionError: it is a subclass
                if retries_left > 0:
                    retries_left -= 1
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                errors.append(exc)
                break
            except litellm.RateLimitError as exc:
                errors.append(exc)
                break
            except SERVER_ERRORS as exc:
                errors.append(exc)
                break
    raise AllProvidersFailedError(errors)


def _cache_lookup(transcription: str) -> tuple[str, dict | None]:
    """The cache key for this transcription and what is stored under it, if anything.

    The key uses the primary provider's model: a cached answer is reused even if it
    was originally produced by the fallback provider.
    """
    key = cache_key(
        transcription,
        settings.llm_model_for(settings.llm_provider),
        build_system_prompt(),
    )
    return key, safe_get(get_cache(), key)


def _cacheable(issues: list[str], finish_reason: str | None) -> bool:
    """Only complete, coherent answers are worth reusing."""
    return not issues and finish_reason != "length"


def _store(key: str, text: str, provider: str, model: str) -> None:
    safe_set(get_cache(), key, {"estimation": text, "provider": provider, "model": model})


def generate_estimation(transcription: str) -> EstimationResult:
    """Return the cached estimation if there is one, otherwise ask the LLM.

    The LLM call goes to the primary provider, rotating to the fallback one when
    it makes sense. A cache hit costs no tokens.
    """
    key, cached = _cache_lookup(transcription)
    if cached:
        return EstimationResult(
            estimation=cached["estimation"],
            model=cached["model"],
            provider=cached["provider"],
            input_tokens=0,
            output_tokens=0,
            cache_hit=True,
        )
    result = _run_with_fallback(lambda provider: _call_provider(provider, transcription))
    if _cacheable(result.issues, result.finish_reason):
        _store(key, result.estimation, result.provider, result.model)
    return result


class EstimationStream:
    """Estimation being generated: iterate it to receive the text chunk by chunk.

    `provider` and `model` are known as soon as the stream opens. Token counts
    and `finish_reason` are filled in once the iteration has finished.
    """

    def __init__(self, provider: str, model: str, first_chunk, chunks):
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


def _open_stream(provider: str, transcription: str) -> EstimationStream:
    """Open a streaming call and wait for its first chunk, so connection, auth and
    rate limit errors surface here, where the fallback policy can still react."""
    response = litellm.completion(
        model=settings.llm_model_for(provider),
        api_key=settings.api_key_for(provider),
        max_tokens=MAX_TOKENS,
        timeout=settings.llm_timeout_seconds,
        num_retries=0,
        stream=True,
        stream_options={"include_usage": True},
        messages=[
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": build_user_message(transcription)},
        ],
    )
    chunks = iter(response)
    first = next(chunks)
    return EstimationStream(provider, first.model, first, chunks)


def stream_estimation(transcription: str) -> EstimationStream:
    """Like generate_estimation, but returns a stream of text chunks.

    The fallback policy only applies until the first chunk arrives. Once text
    has reached the user, a failure in the middle of the stream is raised. A cache
    hit comes back as a stream with the whole answer in one piece; a miss is
    stored once the stream has been read to the end.
    """
    key, cached = _cache_lookup(transcription)
    if cached:
        return CachedStream(cached)

    stream = _run_with_fallback(lambda provider: _open_stream(provider, transcription))

    def store_when_complete(done: EstimationStream) -> None:
        if _cacheable(validate_estimation(done.text), done.finish_reason):
            _store(key, done.text, done.provider, done.model)

    stream.on_complete = store_when_complete
    return stream
