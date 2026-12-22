"""Input guardrails, run before any cache or model call.

Policy: exception. A violation rejects the request (HTTP 400). With
GUARDRAILS_MODE=log it is only recorded, to measure false positives before blocking.
The text itself is never logged.
"""

import re
from functools import lru_cache
from typing import Literal

import structlog
from openai import OpenAI

from app.config import settings

logger = structlog.get_logger()

Reason = Literal["moderation", "prompt_injection", "pii"]

# Heuristics, not a complete defence: the system prompt also declares user text to be data.
_INJECTION = re.compile(
    r"\b(ignore|disregard|forget)\b.{0,30}\b(instructions?|rules|prompts?|everything above)\b"
    r"|\b(ignora|olvida)\b.{0,30}\b(instrucciones|reglas|todo lo anterior)\b"
    r"|\byou are now\b|\ba partir de ahora eres\b"
    r"|</?\s*(system|instructions?|project_description|reference_projects|scope)\s*>",
    re.IGNORECASE,
)

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,3})?\b")
# International numbers with "+", or nine digits grouped as a Spanish phone.
# Deliberately narrow: record counts, budgets and versions are normal project text.
PHONE = re.compile(
    r"\+\d{1,3}[\s.-]?\d(?:[\s.-]?\d){7,11}"
    r"|(?<![\d.,])[6789]\d{2}[\s.-]?\d{3}[\s.-]?\d{3}(?![\d.,]?\d)"
)


class InputViolation(Exception):
    def __init__(self, reason: Reason, message: str):
        self.reason = reason
        self.message = message
        super().__init__(message)


@lru_cache
def openai_client() -> OpenAI | None:
    """For moderation and embeddings; None without an OpenAI key."""
    if not settings.openai_api_key:
        return None
    return OpenAI(api_key=settings.openai_api_key, timeout=5.0, max_retries=1)


def _moderation_categories(text: str) -> list[str]:
    client = openai_client()
    if client is None:
        logger.warning("moderation_unavailable", error_type="NoOpenAIKey")
        return []
    try:
        result = client.moderations.create(model="omni-moderation-latest", input=text).results[0]
    except Exception as exc:  # fail open: an OpenAI outage must not stop estimating
        logger.warning("moderation_unavailable", error_type=type(exc).__name__)
        return []
    if not result.flagged:
        return []
    return [name for name, flagged in result.categories.model_dump().items() if flagged]


def _violation(reason: Reason, message: str) -> None:
    logger.warning("input_guardrail_triggered", reason=reason, mode=settings.guardrails_mode)
    if settings.guardrails_mode == "block":
        raise InputViolation(reason, message)


def check_input(text: str) -> None:
    """Cheap local checks first, then the moderation API."""
    if _INJECTION.search(text):
        _violation("prompt_injection", "El texto contiene instrucciones dirigidas al modelo.")
    if EMAIL.search(text) or IBAN.search(text) or PHONE.search(text):
        _violation("pii", "Quita los datos personales (email, teléfono o IBAN) antes de enviar.")
    if settings.moderation_enabled and (categories := _moderation_categories(text)):
        _violation("moderation", f"Contenido rechazado por moderación: {', '.join(categories)}.")
