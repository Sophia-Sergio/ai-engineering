"""Exact-match response cache, with litellm.completion mocked."""

from types import SimpleNamespace

import fakeredis
import litellm
import pytest

from app.config import settings
from app.services import cache as cache_module
from app.services import llm_service
from app.services.cache import MemoryCache, RedisCache, cache_key, get_cache
from app.services.llm_service import generate_estimation, stream_estimation

GOOD = "Total: 10 horas"


def response(text=GOOD, finish="stop"):
    return SimpleNamespace(
        model="m-1",
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def stream_chunks(*texts, finish="stop"):
    chunks = [
        SimpleNamespace(
            model="m-1",
            choices=[SimpleNamespace(delta=SimpleNamespace(content=t), finish_reason=None)],
            usage=None,
        )
        for t in texts
    ]
    chunks.append(
        SimpleNamespace(
            model="m-1",
            choices=[SimpleNamespace(delta=SimpleNamespace(content=None), finish_reason=finish)],
            usage=None,
        )
    )
    chunks.append(
        SimpleNamespace(
            model="m-1", choices=[], usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        )
    )
    return iter(chunks)


@pytest.fixture
def cache_on(monkeypatch):
    monkeypatch.setattr(settings, "cache_enabled", True)
    monkeypatch.setattr(settings, "redis_url", None)
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    monkeypatch.setattr(settings, "llm_fallback_provider", None)
    monkeypatch.setattr(llm_service, "validate_estimation", lambda text, output_format: [])
    get_cache.cache_clear()


def fake_llm(monkeypatch, outcomes):
    calls = []

    def completion(model, **kwargs):
        calls.append(kwargs.get("stream", False))
        return outcomes.pop(0)

    monkeypatch.setattr(litellm, "completion", completion)
    return calls


# --- key -------------------------------------------------------------------


def test_key_is_stable_and_depends_on_every_input():
    base = cache_key("t", "anthropic/m", "sys")
    assert base == cache_key("t", "anthropic/m", "sys")
    assert base != cache_key("t2", "anthropic/m", "sys")
    assert base != cache_key("t", "openai/m", "sys")
    assert base != cache_key("t", "anthropic/m", "sys with other examples")


# --- backends --------------------------------------------------------------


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
    cache.set("k", {"estimation": "x"})
    assert cache.get("k") == {"estimation": "x"}
    assert 0 < client.ttl("k") <= 60


def test_redis_is_used_when_url_is_set(monkeypatch):
    monkeypatch.setattr(settings, "cache_enabled", True)
    monkeypatch.setattr(settings, "redis_url", "redis://localhost:6399/0")
    get_cache.cache_clear()
    assert isinstance(get_cache(), RedisCache)


def test_disabled_cache_is_none():
    assert get_cache() is None


# --- generate_estimation -----------------------------------------------------


def test_second_identical_request_is_served_from_cache(monkeypatch, cache_on):
    calls = fake_llm(monkeypatch, [response()])
    first = generate_estimation("sys", "misma transcripción")
    second = generate_estimation("sys", "misma transcripción")
    assert len(calls) == 1
    assert (first.cache_hit, second.cache_hit) == (False, True)
    assert second.estimation == first.estimation
    assert (second.input_tokens, second.output_tokens) == (0, 0)


def test_different_transcription_misses(monkeypatch, cache_on):
    calls = fake_llm(monkeypatch, [response(), response()])
    generate_estimation("sys", "uno")
    generate_estimation("sys", "dos")
    assert len(calls) == 2


def test_changed_examples_invalidate_the_entry(monkeypatch, cache_on):
    calls = fake_llm(monkeypatch, [response(), response()])
    generate_estimation("sys", "misma")
    generate_estimation("instrucciones nuevas", "misma")
    assert len(calls) == 2


def test_truncated_answer_is_not_cached(monkeypatch, cache_on):
    calls = fake_llm(monkeypatch, [response(finish="length"), response()])
    generate_estimation("sys", "larga")
    assert not generate_estimation("sys", "larga").cache_hit
    assert len(calls) == 2


def test_answer_with_issues_is_not_cached(monkeypatch, cache_on):
    monkeypatch.setattr(llm_service, "validate_estimation", lambda text, output_format: ["total incoherente"])
    calls = fake_llm(monkeypatch, [response(), response()])
    generate_estimation("sys", "dudosa")
    generate_estimation("sys", "dudosa")
    assert len(calls) == 2


def test_broken_cache_does_not_break_the_request(monkeypatch, cache_on):
    class Broken:
        def get(self, key):
            raise ConnectionError("redis down")

        def set(self, key, value):
            raise ConnectionError("redis down")

    monkeypatch.setattr(llm_service, "get_cache", lambda: Broken())
    fake_llm(monkeypatch, [response()])
    result = generate_estimation("sys", "x")
    assert result.estimation == GOOD and not result.cache_hit


# --- stream_estimation -------------------------------------------------------


def test_stream_miss_is_stored_and_next_request_is_a_hit(monkeypatch, cache_on):
    calls = fake_llm(monkeypatch, [stream_chunks("Total: ", "10 horas")])
    first = stream_estimation("sys", "x")
    assert "".join(first) == GOOD and not first.cache_hit
    second = stream_estimation("sys", "x")
    assert second.cache_hit
    assert "".join(second) == GOOD
    assert (second.input_tokens, second.output_tokens) == (0, 0)
    assert len(calls) == 1


def test_unfinished_stream_is_not_stored(monkeypatch, cache_on):
    calls = fake_llm(monkeypatch, [stream_chunks("a", "b"), stream_chunks("a", "b")])
    partial = iter(stream_estimation("sys", "x"))
    next(partial)  # the reader gives up before the end
    partial.close()
    assert not stream_estimation("sys", "x").cache_hit
    assert len(calls) == 2


def test_truncated_stream_is_not_stored(monkeypatch, cache_on):
    fake_llm(monkeypatch, [stream_chunks("corta", finish="length"), stream_chunks("ok")])
    list(stream_estimation("sys", "x"))
    assert not stream_estimation("sys", "x").cache_hit
