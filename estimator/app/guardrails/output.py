"""Semantic checks on the model's answer. Shape and arithmetic live in the schema.

Policies: personal data is fixed (redacted). The judge is log only by default;
with JUDGE_MODE=block an incoherent estimate is filtered into a safe answer.
"""

import structlog

from app.config import settings
from app.guardrails.input import EMAIL, IBAN, PHONE
from app.prompts.loader import render_judge_prompt
from app.schemas import OUT_OF_SCOPE_PREFIX, EstimationResult, Verdict
from app.services import llm_service

logger = structlog.get_logger()


def redact_pii(result: EstimationResult) -> tuple[EstimationResult, bool]:
    """The result without personal data, and whether anything was replaced."""

    def clean(value):
        if isinstance(value, str):
            for pattern, label in ((EMAIL, "[email]"), (IBAN, "[iban]"), (PHONE, "[teléfono]")):
                value = pattern.sub(label, value)
            return value
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        return value

    original = result.model_dump()
    cleaned = clean(original)
    if cleaned == original:
        return result, False
    logger.warning("output_guardrail_triggered", reason="pii", policy="fix")
    return EstimationResult.model_validate(cleaned), True


def judge(description: str, result: EstimationResult) -> Verdict | None:
    """A second model call that checks the estimate against what was asked.
    None when the judge is off or could not run."""
    if settings.judge_mode == "off" or result.out_of_scope:
        return None
    system, user = render_judge_prompt(description, result)
    try:
        verdict = llm_service.generate_structured(system, user, Verdict).result
    except Exception as exc:  # an extra check must not break a valid estimate
        logger.warning("judge_unavailable", error_type=type(exc).__name__)
        return None
    logger.info(
        "judge_verdict",
        coherent=verdict.coherent,
        problems=len(verdict.problems),
        mode=settings.judge_mode,
    )
    return verdict


def filtered(problems: list[str]) -> EstimationResult:
    return EstimationResult(
        summary=f"{OUT_OF_SCOPE_PREFIX} la estimación generada no superó la revisión de coherencia.",
        confidence_pct=0,
        phases=[],
        total_hours=0,
        total_duration_weeks=0,
        risks=problems,
    )
