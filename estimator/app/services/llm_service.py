"""LLM call for the CAG architecture: static examples travel in every prompt."""

from dataclasses import dataclass, field

from anthropic import Anthropic

from app.config import settings
from app.context.examples import ESTIMATION_EXAMPLES
from app.context.preprocessing import prepare_example
from app.services.postprocessing import validate_estimation

MAX_TOKENS = 2048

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


def generate_estimation(transcription: str) -> EstimationResult:
    """Send the transcription to the configured LLM and return its estimation."""
    if settings.llm_provider != "anthropic":
        raise NotImplementedError(
            f"Provider '{settings.llm_provider}' is not implemented yet"
        )

    client = Anthropic(
        api_key=settings.anthropic_api_key,
        max_retries=settings.llm_max_retries,
    )
    response = client.messages.create(
        model=settings.anthropic_model,
        max_tokens=MAX_TOKENS,
        system=build_system_prompt(),
        messages=[{"role": "user", "content": build_user_message(transcription)}],
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    return EstimationResult(
        estimation=text,
        model=response.model,
        provider="anthropic",
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        issues=validate_estimation(text),
    )
