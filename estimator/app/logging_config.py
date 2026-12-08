"""Structured logging with structlog.

Logs are data, not strings: every event is a dictionary with typed fields, so they
can be filtered and aggregated (cost per day, cache hit rate, p95 latency...).
Readable console output in development, JSON in production (ENV=production).
Context bound with `bind_contextvars` (the request id) is added to every event.
"""

import logging

import structlog

from app.config import settings


def configure_logging(env: str | None = None, level: str | None = None) -> None:
    env = env or settings.env
    level_name = (level or settings.log_level).upper()

    processors = [
        structlog.contextvars.merge_contextvars,  # request_id, path, ...
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
    ]
    if env == "production":
        processors += [structlog.processors.dict_tracebacks, structlog.processors.JSONRenderer()]
    else:
        processors += [structlog.dev.ConsoleRenderer()]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(getattr(logging, level_name)),
    )
