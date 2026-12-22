"""Exact-match cache: backends and its use by the pipeline."""

import fakeredis
import pytest

from app.config import settings
from app.schemas import EstimationRequest
from app.services import cache as cache_module
from app.services import estimation
from app.services.cache import MemoryCache, RedisCache, cache_key, get_cache
from tests.fakes import reply, script

DESCRIPTION = "Panel web de inventario con usuarios, roles y alertas de stock."


def request(description=DESCRIPTION, **changes):
    fields = {"project_type": "web_saas", "detail_level": "medium", "output_format": "line_items"}
    return EstimationRequest(description=description, **fields | changes)


@pytest.fixture
def cache_on(monkeypatch):
    monkeypatch.setattr(settings, "cache_enabled", True)
    monkeypatch.setattr(settings, "redis_url", None)
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    get_cache.cache_clear()


def test_the_key_covers_everything_that_changes_the_answer():
    base = cache_key("t", "anthropic/m", "sys")
    assert base == cache_key("t", "anthropic/m", "sys")
    assert base != cache_key("t2", "anthropic/m", "sys")
    assert base != cache_key("t", "openai/m", "sys")
    assert base != cache_key("t", "anthropic/m", "sys with other examples")


def test_memory_cache_expires_entries(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(cache_module.time, "monotonic", lambda: now[0])
    cache = MemoryCache(ttl=10)
    cache.set("k", {"a": 1})
    assert cache.get("k") == {"a": 1}
    now[0] += 11
    assert cache.get("k") is None


def test_redis_cache_roundtrip_and_ttl():
    client = fakeredis.FakeRedis(decode_responses=True)
    cache = RedisCache(client, ttl=60)
    assert cache.get("k") is None
    cache.set("k", {"a": "x"})
    assert cache.get("k") == {"a": "x"}
    assert 0 < client.ttl("k") <= 60


def test_redis_is_used_when_url_is_set(monkeypatch):
    monkeypatch.setattr(settings, "cache_enabled", True)
    monkeypatch.setattr(settings, "redis_url", "redis://localhost:6399/0")
    get_cache.cache_clear()
    assert isinstance(get_cache(), RedisCache)


def test_an_identical_request_is_served_from_cache(monkeypatch, cache_on):
    calls = script(monkeypatch, {"anthropic": [reply()]})
    first, second = estimation.estimate(request()), estimation.estimate(request())
    assert len(calls) == 1
    assert (first.cached, second.cached, second.cache_kind) == (False, True, "exact")
    assert second.result.model_dump() == first.result.model_dump()
    assert (second.input_tokens, second.output_tokens) == (0, 0)


def test_other_parameters_miss(monkeypatch, cache_on):
    calls = script(monkeypatch, {"anthropic": [reply(), reply()]})
    estimation.estimate(request())
    estimation.estimate(request(detail_level="detailed"))
    assert len(calls) == 2


def test_a_broken_cache_does_not_break_the_request(monkeypatch, cache_on):
    class Broken:
        def get(self, key):
            raise ConnectionError("redis down")

        def set(self, key, value):
            raise ConnectionError("redis down")

    monkeypatch.setattr(estimation, "get_cache", lambda: Broken())
    script(monkeypatch, {"anthropic": [reply()]})
    assert not estimation.estimate(request()).cached


def test_an_entry_with_an_old_shape_is_a_miss(monkeypatch, cache_on):
    monkeypatch.setattr(estimation, "safe_get", lambda cache, key: {"estimation": "texto"})
    script(monkeypatch, {"anthropic": [reply()]})
    assert not estimation.estimate(request()).cached
