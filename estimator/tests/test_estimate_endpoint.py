"""POST /api/v1/estimate, with litellm.completion mocked."""

from types import SimpleNamespace

import litellm
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

BODY = {
    "description": "App móvil con login, chat y notificaciones push.",
    "project_type": "mobile_app",
    "detail_level": "medium",
    "output_format": "narrative",
}
ANSWER = """Visión general.
**Total estimado: 100 horas**
**Equipo recomendado: 2 desarrolladores**
**Duración estimada: 6 semanas**
"""


def test_sends_system_and_user_messages_and_returns_the_text(monkeypatch):
    calls = []

    def fake_completion(model, **kwargs):
        calls.append(kwargs["messages"])
        return SimpleNamespace(
            model="m-1",
            choices=[SimpleNamespace(message=SimpleNamespace(content=ANSWER), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)
    response = client.post("/api/v1/estimate", json=BODY)

    assert response.status_code == 200
    body = response.json()
    assert (body["text"], body["prompt_version"], body["truncated"]) == (ANSWER, "v1", False)
    assert body["issues"] == []  # judged as a narrative, not as a task list
    system, user = calls[0]
    assert (system["role"], user["role"]) == ("system", "user")
    assert "<output_format>" in system["content"]
    assert BODY["description"] in user["content"]
    assert BODY["description"] not in system["content"]


def test_an_invalid_request_is_a_422():
    assert client.post("/api/v1/estimate", json=BODY | {"project_type": "house"}).status_code == 422
