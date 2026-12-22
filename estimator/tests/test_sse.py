"""POST /api/v1/estimate/stream, with litellm.completion mocked."""

import json

import litellm
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from tests.test_streaming import chunk, err, script, stream_of

client = TestClient(app)


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    monkeypatch.setattr(settings, "llm_fallback_provider", "openai")
    monkeypatch.setattr(settings, "llm_timeout_retries", 0)


def parse(body: str) -> list[dict]:
    """Split an SSE body into events: {"event": name or None, "data": decoded JSON}."""
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append({"event": fields.get("event"), "data": json.loads(fields["data"])})
    return events


def post(text="una descripción de proyecto suficientemente larga"):
    body = {
        "description": text,
        "project_type": "web_saas",
        "detail_level": "summary",
        "output_format": "line_items",
    }
    return client.post("/api/v1/estimate/stream", json=body)


def test_streams_text_chunks_then_meta(monkeypatch):
    script(monkeypatch, {"anthropic": [stream_of("Hola", " mundo")], "openai": []})
    response = post()
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse(response.text)
    assert [e["data"] for e in events if e["event"] is None] == ["Hola", " mundo"]
    meta = events[-1]
    assert meta["event"] == "meta"
    assert meta["data"] | {"issues": None} == {
        "prompt_version": "v1", "provider": "anthropic", "model": "m-1", "input_tokens": 11, "output_tokens": 7,
        "finish_reason": "stop", "truncated": False, "cache_hit": False, "issues": None,
    }
    assert isinstance(meta["data"]["issues"], list)


def test_meta_flags_truncation(monkeypatch):
    script(monkeypatch, {"anthropic": [stream_of("corta", finish="length")], "openai": []})
    meta = parse(post().text)[-1]
    assert meta["data"]["truncated"] is True
    assert meta["data"]["finish_reason"] == "length"


def test_rotates_to_fallback_before_first_chunk(monkeypatch):
    script(monkeypatch, {"anthropic": [err(litellm.RateLimitError)], "openai": [stream_of("ok")]})
    meta = parse(post().text)[-1]
    assert meta["data"]["provider"] == "openai"


@pytest.mark.parametrize(
    "anthropic_error, openai_error, status",
    [
        (litellm.RateLimitError, litellm.RateLimitError, 429),
        (litellm.InternalServerError, litellm.RateLimitError, 503),
    ],
)
def test_failure_before_first_chunk_is_an_http_error(
    monkeypatch, anthropic_error, openai_error, status
):
    script(monkeypatch, {"anthropic": [err(anthropic_error)], "openai": [err(openai_error)]})
    response = post()
    assert response.status_code == status
    assert response.headers["content-type"].startswith("application/json")


def test_auth_error_is_a_502(monkeypatch):
    script(monkeypatch, {"anthropic": [err(litellm.AuthenticationError)], "openai": []})
    assert post().status_code == 502


def test_failure_mid_stream_becomes_an_error_event(monkeypatch):
    def broken():
        yield chunk("parcial")
        raise err(litellm.APIConnectionError)

    script(monkeypatch, {"anthropic": [broken()], "openai": []})
    response = post()
    assert response.status_code == 200  # headers were already sent
    events = parse(response.text)
    assert events[0]["data"] == "parcial"
    assert events[-1]["event"] == "error"
    assert not any(e["event"] == "meta" for e in events)


def test_cache_hit_streams_whole_answer_in_one_event(monkeypatch):
    from app.services import cache, llm_service

    monkeypatch.setattr(settings, "cache_enabled", True)
    monkeypatch.setattr(llm_service, "validate_estimation", lambda text, output_format: [])

    cache.get_cache.cache_clear()
    script(monkeypatch, {"anthropic": [stream_of("Total: 10 ", "horas")], "openai": []})
    assert post("el mismo proyecto descrito dos veces").status_code == 200  # miss: stored once read to the end
    events = parse(post("el mismo proyecto descrito dos veces").text)  # hit: the script has no more answers
    assert events[0]["data"] == "Total: 10 horas"
    assert events[-1]["data"]["cache_hit"] is True
    assert events[-1]["data"]["output_tokens"] == 0
    cache.get_cache.cache_clear()


def test_a_short_description_is_rejected():
    assert post("corta").status_code == 422
