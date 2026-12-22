"""Structured logging: events emitted by the service, request id, console and JSON output."""

import json
from types import SimpleNamespace

import litellm
import pytest
import structlog
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from app.config import settings
from app.logging_config import configure_logging
from app.main import app
from app.services import llm_service
from app.services.cache import get_cache
from app.services.llm_service import generate_estimation, stream_estimation


def response(text="Total: 10 horas", finish="stop"):
    return SimpleNamespace(
        model="m-1",
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=200),
    )


def stream_of(*texts):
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
            choices=[SimpleNamespace(delta=SimpleNamespace(content=None), finish_reason="stop")],
            usage=None,
        )
    )
    chunks.append(
        SimpleNamespace(
            model="m-1", choices=[], usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=200)
        )
    )
    return iter(chunks)


def err(cls):
    return cls(message="boom", llm_provider="x", model="x")


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    monkeypatch.setattr(settings, "llm_fallback_provider", "openai")
    monkeypatch.setattr(settings, "llm_timeout_retries", 1)
    monkeypatch.setattr(llm_service, "validate_estimation", lambda text, output_format: [])
    monkeypatch.setattr(llm_service.time, "sleep", lambda s: None)
    yield
    structlog.reset_defaults()


def script(monkeypatch, behaviours):
    def completion(model, **kwargs):
        outcome = behaviours[model.split("/")[0]].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(litellm, "completion", completion)


def events(logs, name):
    return [e for e in logs if e["event"] == name]


# --- service events -------------------------------------------------------------


def test_successful_call_logs_start_and_completion_with_cost(monkeypatch):
    script(monkeypatch, {"anthropic": [response()], "openai": []})
    with capture_logs() as logs:
        generate_estimation("sys", "transcripción privada")
    assert [e["event"] for e in logs] == ["llm_call_started", "llm_call_completed"]
    done = logs[1]
    assert done["provider"] == "anthropic"
    assert (done["tokens_in"], done["tokens_out"]) == (1000, 200)
    assert done["cost_usd"] > 0
    assert done["latency_ms"] >= 0
    assert done["cache_hit"] is False and done["fallback_used"] is False
    assert done["finish_reason"] == "stop"


def test_the_prompt_text_is_never_logged(monkeypatch):
    script(monkeypatch, {"anthropic": [response()], "openai": []})
    with capture_logs() as logs:
        generate_estimation("sys", "texto-secreto-del-cliente")
    assert "texto-secreto-del-cliente" not in json.dumps(logs, default=str)
    assert logs[0]["prompt_chars"] == len("sys") + len("texto-secreto-del-cliente")


def test_rate_limit_logs_rotation_and_marks_fallback_used(monkeypatch):
    script(monkeypatch, {"anthropic": [err(litellm.RateLimitError)], "openai": [response()]})
    with capture_logs() as logs:
        generate_estimation("sys", "x")
    failed = events(logs, "llm_call_failed")[0]
    assert (failed["error_type"], failed["action"], failed["next_provider"]) == (
        "RateLimitError", "rotate", "openai",
    )
    done = events(logs, "llm_call_completed")[0]
    assert done["provider"] == "openai" and done["fallback_used"] is True


def test_timeout_logs_a_retry_with_the_wait(monkeypatch):
    script(monkeypatch, {"anthropic": [err(litellm.Timeout), response()], "openai": []})
    with capture_logs() as logs:
        generate_estimation("sys", "x")
    failed = events(logs, "llm_call_failed")[0]
    assert (failed["action"], failed["attempt"], failed["wait_s"]) == ("retry", 1, 1.0)


def test_auth_error_is_logged_as_raise(monkeypatch):
    script(monkeypatch, {"anthropic": [err(litellm.AuthenticationError)], "openai": []})
    with capture_logs() as logs, pytest.raises(litellm.AuthenticationError):
        generate_estimation("sys", "x")
    failed = events(logs, "llm_call_failed")[0]
    assert (failed["action"], failed["log_level"]) == ("raise", "error")


def test_all_providers_failing_is_logged(monkeypatch):
    script(
        monkeypatch,
        {"anthropic": [err(litellm.RateLimitError)], "openai": [err(litellm.InternalServerError)]},
    )
    with capture_logs() as logs, pytest.raises(llm_service.AllProvidersFailedError):
        generate_estimation("sys", "x")
    assert [e["action"] for e in events(logs, "llm_call_failed")] == ["rotate", "give_up"]
    assert events(logs, "all_providers_failed")[0]["error_types"] == [
        "RateLimitError", "InternalServerError",
    ]


def test_stream_logs_completion_when_read_to_the_end(monkeypatch):
    script(monkeypatch, {"anthropic": [stream_of("a", "b")], "openai": []})
    with capture_logs() as logs:
        stream = stream_estimation("sys", "x")
        assert not events(logs, "llm_call_completed")  # nothing until the end
        "".join(stream)
    done = events(logs, "llm_call_completed")[0]
    assert done["stream"] is True and done["first_chunk_ms"] >= 0
    assert (done["tokens_in"], done["tokens_out"]) == (1000, 200)


def test_cache_hit_miss_store_and_skip_are_logged(monkeypatch):
    monkeypatch.setattr(settings, "cache_enabled", True)
    monkeypatch.setattr(settings, "redis_url", None)
    get_cache.cache_clear()
    script(monkeypatch, {"anthropic": [response(), response(finish="length")], "openai": []})
    with capture_logs() as logs:
        generate_estimation("sys", "uno")  # miss, stored
        generate_estimation("sys", "uno")  # hit
        generate_estimation("sys", "dos")  # miss, truncated: skipped
    assert [e["hit"] for e in events(logs, "cache_lookup")] == [False, True, False]
    assert len(events(logs, "cache_stored")) == 1
    assert events(logs, "cache_skipped")[0]["reason"] == "truncated"
    hit = [e for e in events(logs, "llm_call_completed") if e["cache_hit"]][0]
    assert (hit["tokens_in"], hit["cost_usd"]) == (0, 0.0)
    get_cache.cache_clear()


# --- request id ---------------------------------------------------------------------


def test_every_response_has_a_request_id_header():
    r = TestClient(app).get("/health")
    assert len(r.headers["x-request-id"]) == 12


def test_a_valid_incoming_request_id_is_kept_and_an_invalid_one_replaced():
    client = TestClient(app)
    assert client.get("/health", headers={"x-request-id": "abc-123"}).headers["x-request-id"] == "abc-123"
    replaced = client.get("/health", headers={"x-request-id": "bad id\n{}"}).headers["x-request-id"]
    assert replaced != "bad id\n{}" and len(replaced) == 12


def test_request_id_reaches_the_logs_of_the_endpoint(monkeypatch, capsys):
    configure_logging(env="production", level="INFO")
    script(monkeypatch, {"anthropic": [response()], "openai": []})
    TestClient(app).post(
        "/api/v1/estimate", json={"description": "una descripción suficientemente larga", "project_type": "web_saas",
                                 "detail_level": "summary", "output_format": "line_items"}, headers={"x-request-id": "req-42"}
    )
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert {e["request_id"] for e in lines} == {"req-42"}
    assert {"llm_call_started", "llm_call_completed", "request_completed"} <= {e["event"] for e in lines}
    completed = [e for e in lines if e["event"] == "request_completed"][0]
    assert (completed["status_code"], completed["path"]) == (200, "/api/v1/estimate")


# --- output modes ---------------------------------------------------------------------


def test_production_renders_json(capsys):
    configure_logging(env="production", level="INFO")
    structlog.contextvars.bind_contextvars(request_id="r1")
    structlog.get_logger().info("something_happened", provider="openai")
    structlog.contextvars.clear_contextvars()
    record = json.loads(capsys.readouterr().out)
    assert record["event"] == "something_happened"
    assert (record["provider"], record["request_id"], record["level"]) == ("openai", "r1", "info")
    assert "timestamp" in record


def test_development_renders_readable_console_output(capsys):
    configure_logging(env="development", level="INFO")
    structlog.get_logger().info("something_happened", provider="openai")
    out = capsys.readouterr().out
    assert "something_happened" in out and "provider" in out
    assert not out.lstrip().startswith("{")


def test_log_level_filters_events(capsys):
    configure_logging(env="production", level="WARNING")
    structlog.get_logger().info("quiet")
    structlog.get_logger().warning("loud")
    assert "quiet" not in capsys.readouterr().out
