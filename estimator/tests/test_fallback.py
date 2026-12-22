"""Error policy and structured output of generate_structured, with litellm mocked."""

import litellm
import pytest
from instructor.core import InstructorRetryException

from app.config import settings
from app.schemas import EstimationResult
from app.services import llm_service
from app.services.llm_service import AllProvidersFailedError
from tests.fakes import ESTIMATE, err, providers, reply, script


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    monkeypatch.setattr(settings, "llm_fallback_provider", "openai")
    monkeypatch.setattr(settings, "llm_timeout_retries", 2)
    sleeps: list[float] = []
    monkeypatch.setattr(llm_service.time, "sleep", sleeps.append)
    return sleeps


def generate():
    return llm_service.generate_structured("sys", "user", EstimationResult)


def test_returns_a_typed_result_with_usage(monkeypatch):
    calls = script(monkeypatch, {"anthropic": [reply()], "openai": []})
    done = generate()
    assert done.result.total_hours == 100
    assert (done.provider, done.input_tokens, done.output_tokens) == ("anthropic", 10, 5)
    assert [m["role"] for m in calls[0]["messages"]] == ["system", "user"]


def test_a_broken_business_rule_is_sent_back_to_the_model(monkeypatch):
    calls = script(monkeypatch, {"anthropic": [reply(ESTIMATE | {"total_hours": 1}), reply()], "openai": []})
    done = generate()
    assert done.result.total_hours == 100
    assert len(calls) == 2
    assert "sum of the phase hours" in str(calls[1]["messages"])
    assert done.input_tokens == 20  # both attempts are paid for


def test_gives_up_after_three_invalid_answers_without_rotating(monkeypatch):
    bad = reply(ESTIMATE | {"total_hours": 1})
    calls = script(monkeypatch, {"anthropic": [bad, bad, bad], "openai": []})
    with pytest.raises(InstructorRetryException):
        generate()
    assert providers(calls) == ["anthropic"] * 3


def test_auth_error_is_raised_without_retry_or_rotation(monkeypatch):
    calls = script(monkeypatch, {"anthropic": [err(litellm.AuthenticationError)], "openai": []})
    with pytest.raises(litellm.AuthenticationError):
        generate()
    assert providers(calls) == ["anthropic"]


@pytest.mark.parametrize("error", [litellm.RateLimitError, litellm.InternalServerError])
def test_transient_provider_errors_rotate(monkeypatch, error):
    calls = script(monkeypatch, {"anthropic": [err(error)], "openai": [reply()]})
    assert generate().provider == "openai"
    assert providers(calls) == ["anthropic", "openai"]


def test_timeout_retries_with_backoff_then_rotates(monkeypatch, config):
    calls = script(monkeypatch, {"anthropic": [err(litellm.Timeout)] * 3, "openai": [reply()]})
    assert generate().provider == "openai"
    assert providers(calls) == ["anthropic"] * 3 + ["openai"]
    assert config == [1.0, 2.0]


def test_all_providers_failing_raises_with_every_error(monkeypatch):
    script(monkeypatch, {"anthropic": [err(litellm.RateLimitError)], "openai": [err(litellm.ServiceUnavailableError)]})
    with pytest.raises(AllProvidersFailedError) as exc:
        generate()
    assert len(exc.value.errors) == 2


@pytest.mark.parametrize("error", [litellm.AuthenticationError, litellm.RateLimitError])
def test_an_unwrapped_provider_error_has_no_cycle_in_its_chain(monkeypatch, error):
    """A cycle makes anything that walks the chain (tracebacks, loggers) loop forever."""
    monkeypatch.setattr(settings, "llm_fallback_provider", None)
    script(monkeypatch, {"anthropic": [err(error)]})
    with pytest.raises((litellm.AuthenticationError, AllProvidersFailedError)) as exc:
        generate()
    seen, pending = [], [getattr(exc.value, "errors", [exc.value])[0]]
    while pending:
        current = pending.pop()
        assert current not in seen, "cycle"
        seen.append(current)
        pending += [e for e in (current.__cause__, current.__context__) if e is not None]
