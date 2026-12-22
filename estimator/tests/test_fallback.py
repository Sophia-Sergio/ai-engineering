"""Fallback policy of generate_estimation, with litellm.completion mocked."""

from types import SimpleNamespace

import litellm
import pytest

from app.config import settings
from app.services import llm_service
from app.services.llm_service import AllProvidersFailedError, generate_estimation

TEXT = "Total: 10 horas"


def ok_response(model: str) -> SimpleNamespace:
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(message=SimpleNamespace(content=TEXT), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def err(cls):
    return cls(message="boom", llm_provider="x", model="x")


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    monkeypatch.setattr(settings, "llm_fallback_provider", "openai")
    monkeypatch.setattr(settings, "llm_timeout_retries", 2)
    monkeypatch.setattr(llm_service, "validate_estimation", lambda text, output_format: [])
    sleeps: list[float] = []
    monkeypatch.setattr(llm_service.time, "sleep", sleeps.append)
    return sleeps


def script(monkeypatch, behaviours: dict[str, list]):
    """Each provider gets a list of outcomes (exception to raise or a response)."""
    calls: list[str] = []

    def fake_completion(model, **_):
        provider = model.split("/")[0]
        calls.append(provider)
        outcome = behaviours[provider].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(litellm, "completion", fake_completion)
    return calls


def test_primary_success_does_not_touch_fallback(monkeypatch):
    calls = script(monkeypatch, {"anthropic": [ok_response("claude")], "openai": []})
    result = generate_estimation("sys", "x")
    assert (result.provider, calls) == ("anthropic", ["anthropic"])


def test_auth_error_is_raised_without_retry_or_rotation(monkeypatch):
    calls = script(monkeypatch, {"anthropic": [err(litellm.AuthenticationError)], "openai": []})
    with pytest.raises(litellm.AuthenticationError):
        generate_estimation("sys", "x")
    assert calls == ["anthropic"]


def test_rate_limit_rotates_to_fallback(monkeypatch):
    calls = script(
        monkeypatch,
        {"anthropic": [err(litellm.RateLimitError)], "openai": [ok_response("gpt")]},
    )
    result = generate_estimation("sys", "x")
    assert (result.provider, calls) == ("openai", ["anthropic", "openai"])


def test_timeout_retries_with_backoff_before_succeeding(monkeypatch, config):
    calls = script(
        monkeypatch,
        {"anthropic": [err(litellm.Timeout), err(litellm.Timeout), ok_response("claude")], "openai": []},
    )
    result = generate_estimation("sys", "x")
    assert (result.provider, calls) == ("anthropic", ["anthropic"] * 3)
    assert config == [1.0, 2.0]


def test_timeout_exhausts_retries_then_rotates(monkeypatch):
    calls = script(
        monkeypatch,
        {"anthropic": [err(litellm.Timeout)] * 3, "openai": [ok_response("gpt")]},
    )
    result = generate_estimation("sys", "x")
    assert (result.provider, calls) == ("openai", ["anthropic"] * 3 + ["openai"])


def test_server_error_rotates(monkeypatch):
    calls = script(
        monkeypatch,
        {"anthropic": [err(litellm.InternalServerError)], "openai": [ok_response("gpt")]},
    )
    assert generate_estimation("sys", "x").provider == "openai"
    assert calls == ["anthropic", "openai"]


def test_all_providers_failing_raises_with_every_error(monkeypatch):
    script(
        monkeypatch,
        {"anthropic": [err(litellm.RateLimitError)], "openai": [err(litellm.ServiceUnavailableError)]},
    )
    with pytest.raises(AllProvidersFailedError) as exc:
        generate_estimation("sys", "x")
    assert len(exc.value.errors) == 2


def test_without_fallback_provider_a_rate_limit_fails(monkeypatch):
    monkeypatch.setattr(settings, "llm_fallback_provider", None)
    calls = script(monkeypatch, {"anthropic": [err(litellm.RateLimitError)], "openai": []})
    with pytest.raises(AllProvidersFailedError):
        generate_estimation("sys", "x")
    assert calls == ["anthropic"]
