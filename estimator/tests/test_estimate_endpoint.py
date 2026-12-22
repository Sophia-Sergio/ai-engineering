"""POST /api/v1/estimate, with litellm.completion mocked."""

import litellm
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from tests.fakes import ESTIMATE, err, reply, script

client = TestClient(app)

BODY = {
    "description": "App móvil con login, chat y notificaciones push.",
    "project_type": "mobile_app",
    "detail_level": "medium",
    "output_format": "narrative",
}


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    monkeypatch.setattr(settings, "llm_fallback_provider", "openai")


def post(**changes):
    return client.post("/api/v1/estimate", json=BODY | changes)


def test_returns_the_validated_estimate(monkeypatch):
    calls = script(monkeypatch, {"anthropic": [reply()]})
    body = post().json()
    assert body["result"]["total_hours"] == ESTIMATE["total_hours"]
    assert (body["prompt_version"], body["cached"], body["provider"]) == ("v1", False, "anthropic")
    system, user = calls[0]["messages"]
    assert BODY["description"] in user["content"]
    assert BODY["description"] not in system["content"]


def test_an_invalid_request_is_a_422():
    assert post(project_type="house").status_code == 422
    assert client.post("/api/v1/estimate?prompt_version=../v1", json=BODY).status_code == 422


@pytest.mark.parametrize(
    "outcomes, status",
    [
        ({"anthropic": [err(litellm.RateLimitError)], "openai": [err(litellm.RateLimitError)]}, 429),
        ({"anthropic": [err(litellm.InternalServerError)], "openai": [err(litellm.RateLimitError)]}, 503),
        ({"anthropic": [err(litellm.AuthenticationError)]}, 502),
        ({"anthropic": [reply(ESTIMATE | {"total_hours": 1})] * 3}, 502),
    ],
    ids=["rate-limit", "unavailable", "auth", "never-valid"],
)
def test_failures_map_to_a_status_without_internal_details(monkeypatch, outcomes, status):
    script(monkeypatch, outcomes)
    response = post()
    assert response.status_code == status
    assert "boom" not in response.text
