"""Structured logging: events of the pipeline, request id, privacy."""

import json

import litellm
import pytest
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from app.config import settings
from app.logging_config import configure_logging
from app.main import app
from app.schemas import EstimationResult
from app.services import llm_service
from tests.fakes import ESTIMATE, err, reply, script

SECRET = "texto-secreto-del-cliente para estimar"


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    monkeypatch.setattr(settings, "llm_fallback_provider", "openai")
    yield
    configure_logging()


def events(logs, name):
    return [entry for entry in logs if entry["event"] == name]


def test_a_call_logs_tokens_cost_and_latency_but_never_the_text(monkeypatch):
    script(monkeypatch, {"anthropic": [reply()]})
    with capture_logs() as logs:
        llm_service.generate_structured("sys", SECRET, EstimationResult)
    assert SECRET not in json.dumps(logs, default=str)
    done = events(logs, "llm_call_completed")[0]
    assert (done["tokens_in"], done["tokens_out"], done["fallback_used"]) == (10, 5, False)
    assert done["latency_ms"] >= 0


def test_a_rotation_is_logged_and_marks_the_fallback(monkeypatch):
    script(monkeypatch, {"anthropic": [err(litellm.RateLimitError)], "openai": [reply()]})
    with capture_logs() as logs:
        llm_service.generate_structured("sys", "user", EstimationResult)
    assert events(logs, "llm_call_failed")[0]["action"] == "rotate"
    assert events(logs, "llm_call_completed")[0]["fallback_used"] is True


def test_the_request_id_reaches_the_logs_of_the_endpoint(monkeypatch, capsys):
    configure_logging(env="production", level="INFO")
    script(monkeypatch, {"anthropic": [reply()]})
    body = {"description": SECRET, "project_type": "web_saas",
            "detail_level": "summary", "output_format": "line_items"}
    TestClient(app).post("/api/v1/estimate", json=body, headers={"x-request-id": "req-42"})
    out = capsys.readouterr().out
    assert SECRET not in out
    lines = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    assert {e["request_id"] for e in lines} == {"req-42"}
    assert {"estimation_requested", "llm_call_completed", "request_completed"} <= {e["event"] for e in lines}


def test_each_invalid_answer_is_logged_with_the_rule_it_broke(monkeypatch):
    script(monkeypatch, {"anthropic": [reply(ESTIMATE | {"total_hours": 1}), reply()]})
    with capture_logs() as logs:
        llm_service.generate_structured("sys", "user", EstimationResult)
    invalid = events(logs, "llm_answer_invalid")
    assert len(invalid) == 1 and invalid[0]["attempt"] == 1
    assert "sum of the phase hours" in invalid[0]["errors"][0]
