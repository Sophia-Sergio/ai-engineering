import re
import time
import uuid

import structlog
from fastapi import FastAPI, Request

from app.logging_config import configure_logging
from app.routers import estimations

configure_logging()
logger = structlog.get_logger()

_VALID_REQUEST_ID = re.compile(r"^[\w.-]{1,64}$")

app = FastAPI(
    title="Estimador CAG",
    description=(
        "Genera estimaciones de proyectos de software a partir de parámetros "
        "tipados. El prompt vive en plantillas versionadas y, con arquitectura "
        "CAG, incluye estimaciones previas en cada llamada al LLM."
    ),
    version="0.1.0",
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Give every request an id and bind it to all the logs it produces."""
    incoming = request.headers.get("x-request-id", "")
    request_id = incoming if _VALID_REQUEST_ID.match(incoming) else uuid.uuid4().hex[:12]
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(
        request_id=request_id, method=request.method, path=request.url.path
    )
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("request_failed", duration_ms=round((time.perf_counter() - started) * 1000, 1))
        raise
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_completed",
        status_code=response.status_code,
        duration_ms=round((time.perf_counter() - started) * 1000, 1),
    )
    return response


app.include_router(estimations.router, prefix="/api/v1", tags=["estimations"])


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
