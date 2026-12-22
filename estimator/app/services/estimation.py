"""The estimation pipeline. The router only translates its errors into HTTP."""

import structlog
from pydantic import ValidationError

from app.config import settings
from app.guardrails.input import check_input
from app.guardrails.output import filtered, judge, redact_pii
from app.prompts.loader import render_estimation_prompt
from app.schemas import EstimationRequest, EstimationResponse, EstimationResult
from app.services import llm_service
from app.services.cache import cache_key, get_cache, safe_get, safe_set
from app.services.semantic_cache import bucket_for, get_semantic_cache

logger = structlog.get_logger()


def estimate(request: EstimationRequest, prompt_version: str = "v1") -> EstimationResponse:
    check_input(request.user_texts())  # before the cache: a hit must pass it too
    system, user = render_estimation_prompt(request, prompt_version)
    model = settings.llm_model_for(settings.llm_provider)
    key = cache_key(user, model, system)

    cached = _from_entry(safe_get(get_cache(), key), "exact")
    if cached:
        return cached

    # The exact cache goes first because it costs no embedding.
    semantic = get_semantic_cache()
    vector = semantic.embed(request.description) if semantic else None
    if vector:
        references = request.model_dump(mode="json")["reference_projects"]
        bucket = bucket_for(prompt_version, model, system, references)
        cached = _from_entry(semantic.lookup(bucket, vector), "semantic")
        if cached:
            return cached

    done = llm_service.generate_structured(system, user, EstimationResult)
    result, redacted = redact_pii(done.result)
    warnings = ["Se ocultaron datos personales en la respuesta."] if redacted else []
    verdict = judge(request.user_texts(), result)
    rejected = verdict is not None and not verdict.coherent
    if rejected and settings.judge_mode == "block":
        result = filtered(verdict.problems)
        warnings.append("La revisión de coherencia rechazó la estimación: " + "; ".join(verdict.problems))

    response = EstimationResponse(
        result=result,
        warnings=warnings,
        prompt_version=prompt_version,
        model=done.model,
        provider=done.provider,
        input_tokens=done.input_tokens,
        output_tokens=done.output_tokens,
    )
    if not rejected:  # the cache repeats mistakes as fast as good answers
        entry = response.model_dump(mode="json")
        safe_set(get_cache(), key, entry)
        if vector:
            semantic.store(bucket, vector, entry)
    return response


def _from_entry(entry: dict | None, kind: str) -> EstimationResponse | None:
    """A stored response as a cache hit. An entry from an older schema is a miss."""
    if entry is None:
        return None
    try:
        response = EstimationResponse.model_validate(entry)
    except ValidationError:
        logger.warning("cache_entry_invalid", kind=kind)
        return None
    logger.info("cache_hit", kind=kind)
    return response.model_copy(
        update={"cached": True, "cache_kind": kind, "input_tokens": 0, "output_tokens": 0}
    )
