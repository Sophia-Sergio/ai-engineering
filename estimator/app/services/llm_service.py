"""LLM call for the CAG architecture: static examples travel in every prompt."""

import time
from dataclasses import dataclass, field

import litellm

from app.config import settings
from app.context.examples import ESTIMATION_EXAMPLES
from app.context.preprocessing import prepare_example
from app.services.postprocessing import validate_estimation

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


def build_system_prompt() -> str:
    """System instructions plus the cleaned static examples (the CAG context)."""
    prepared = [prepare_example(ex) for ex in ESTIMATION_EXAMPLES]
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
    )


def generate_estimation(transcription: str) -> EstimationResult:
    """Call the primary provider, rotating to the fallback one when it makes sense.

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
                return _call_provider(provider, transcription)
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
