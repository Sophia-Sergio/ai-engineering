"""Streaming service and Streamlit app, with litellm.completion mocked."""

from types import SimpleNamespace

import litellm
import pytest

from app.config import settings
from app.services import llm_service
from app.services.llm_service import AllProvidersFailedError, stream_estimation


def chunk(text=None, finish=None, usage=None, model="m-1", with_choice=True):
    choices = (
        [SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason=finish)]
        if with_choice
        else []
    )
    return SimpleNamespace(model=model, choices=choices, usage=usage)


def stream_of(*texts, finish="stop"):
    chunks = [chunk(t) for t in texts]
    chunks.append(chunk(finish=finish))
    chunks.append(
        chunk(with_choice=False, usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7))
    )
    return iter(chunks)


def err(cls):
    return cls(message="boom", llm_provider="x", model="x")


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    monkeypatch.setattr(settings, "llm_fallback_provider", "openai")
    monkeypatch.setattr(settings, "llm_timeout_retries", 0)


def script(monkeypatch, behaviours):
    calls = []

    def fake_completion(model, **kwargs):
        provider = model.split("/")[0]
        calls.append((provider, kwargs.get("stream")))
        outcome = behaviours[provider].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(litellm, "completion", fake_completion)
    return calls


def test_stream_yields_text_and_records_usage(monkeypatch):
    script(monkeypatch, {"anthropic": [stream_of("Hola", " mundo")], "openai": []})
    stream = stream_estimation("sys", "x")
    assert (stream.provider, stream.model) == ("anthropic", "m-1")
    assert "".join(stream) == "Hola mundo"
    assert (stream.input_tokens, stream.output_tokens) == (11, 7)
    assert not stream.truncated


def test_stream_flags_truncation(monkeypatch):
    script(monkeypatch, {"anthropic": [stream_of("corta", finish="length")], "openai": []})
    stream = stream_estimation("sys", "x")
    list(stream)
    assert stream.truncated


def test_error_before_first_chunk_rotates_to_fallback(monkeypatch):
    calls = script(
        monkeypatch,
        {"anthropic": [err(litellm.RateLimitError)], "openai": [stream_of("ok")]},
    )
    stream = stream_estimation("sys", "x")
    assert stream.provider == "openai"
    assert "".join(stream) == "ok"
    assert calls == [("anthropic", True), ("openai", True)]


def test_auth_error_is_not_rotated(monkeypatch):
    calls = script(monkeypatch, {"anthropic": [err(litellm.AuthenticationError)], "openai": []})
    with pytest.raises(litellm.AuthenticationError):
        stream_estimation("sys", "x")
    assert len(calls) == 1


def test_all_providers_failing(monkeypatch):
    script(
        monkeypatch,
        {"anthropic": [err(litellm.InternalServerError)], "openai": [err(litellm.RateLimitError)]},
    )
    with pytest.raises(AllProvidersFailedError):
        stream_estimation("sys", "x")
