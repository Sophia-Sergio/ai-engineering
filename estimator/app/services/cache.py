"""Exact-match cache for LLM responses.

The same transcription, with the same model and the same system prompt, always
gives an estimation we are happy to reuse, so it is not regenerated. The key
includes everything that changes the answer: when the CAG examples (part of the
system prompt) change, the keys change and the old entries simply expire.
"""

import hashlib
import json
import logging
import time
from functools import lru_cache
from typing import Protocol

import redis

from app.config import settings

logger = logging.getLogger(__name__)


def cache_key(transcription: str, model: str, system_prompt: str) -> str:
    raw = json.dumps(
        {"prompt": transcription, "model": model, "system_prompt": system_prompt},
        sort_keys=True,
    )
    return f"llm:{hashlib.sha256(raw.encode()).hexdigest()}"


class Cache(Protocol):
    def get(self, key: str) -> dict | None: ...

    def set(self, key: str, value: dict) -> None: ...


class MemoryCache:
    """Process-local cache with a TTL. Fine for development and a single worker."""

    def __init__(self, ttl: int):
        self.ttl = ttl
        self._entries: dict[str, tuple[float, dict]] = {}

    def get(self, key: str) -> dict | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() >= expires_at:
            del self._entries[key]
            return None
        return value

    def set(self, key: str, value: dict) -> None:
        self._entries[key] = (time.monotonic() + self.ttl, value)


class RedisCache:
    """Shared cache: survives restarts and is seen by every worker."""

    def __init__(self, client: redis.Redis, ttl: int):
        self.client = client
        self.ttl = ttl

    def get(self, key: str) -> dict | None:
        raw = self.client.get(key)
        return json.loads(raw) if raw else None

    def set(self, key: str, value: dict) -> None:
        self.client.setex(key, self.ttl, json.dumps(value))


@lru_cache
def get_cache() -> Cache | None:
    """The configured cache, or None when caching is disabled."""
    if not settings.cache_enabled:
        return None
    if settings.redis_url:
        client = redis.Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=1,
            socket_timeout=1,
        )
        return RedisCache(client, settings.cache_ttl_seconds)
    return MemoryCache(settings.cache_ttl_seconds)


def safe_get(cache: Cache | None, key: str) -> dict | None:
    """A cache failure must never break a request: it is only an optimisation."""
    if cache is None:
        return None
    try:
        return cache.get(key)
    except Exception:
        logger.warning("cache read failed, treating it as a miss", exc_info=True)
        return None


def safe_set(cache: Cache | None, key: str, value: dict) -> None:
    if cache is None:
        return
    try:
        cache.set(key, value)
    except Exception:
        logger.warning("cache write failed, answer not stored", exc_info=True)
