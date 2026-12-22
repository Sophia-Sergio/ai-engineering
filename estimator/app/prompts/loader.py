"""The only place where Python touches the prompt templates."""

import hashlib
from pathlib import Path

import structlog
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from app.context.examples import ESTIMATION_EXAMPLES
from app.context.preprocessing import prepare_example
from app.schemas import EstimationRequest

logger = structlog.get_logger()

PROMPTS_DIR = Path(__file__).parent

_env = Environment(
    loader=FileSystemLoader(PROMPTS_DIR),
    undefined=StrictUndefined,  # a missing variable fails instead of rendering empty
    trim_blocks=True,
    lstrip_blocks=True,
)


def reference_estimations() -> list[dict]:
    """The static CAG examples after preprocessing, as they reach the prompt."""
    return [prepare_example(example) for example in ESTIMATION_EXAMPLES]


def render_judge_prompt(description: str, result, version: str = "v1") -> tuple[str, str]:
    context = {"description": description, "estimate": result.model_dump_json(indent=1)}
    system, user = (
        _env.get_template(f"judge/{version}/{name}.j2").render(context)
        for name in ("system", "user")
    )
    return system, user


def render_estimation_prompt(request: EstimationRequest, version: str = "v1") -> tuple[str, str]:
    """(system, user) messages for a request, using the templates of `version`."""
    context = request.model_dump(mode="json") | {
        "version": version,
        "references": reference_estimations(),
    }
    system, user = (
        _env.get_template(f"estimation/{version}/{name}.j2").render(context)
        for name in ("system", "user")
    )
    # A hash tells which exact prompt ran without putting the user's text in the logs.
    logger.info(
        "prompt_rendered",
        version=version,
        prompt_hash=hashlib.sha256(f"{system}\0{user}".encode()).hexdigest()[:12],
    )
    return system, user
