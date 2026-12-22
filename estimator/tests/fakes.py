"""Fakes for litellm: tool-call responses as Instructor expects them."""

import json

import litellm

PHASE = {"name": "Backend API", "hours": 60, "duration_weeks": 3, "confidence_pct": 80}
ESTIMATE = {
    "summary": "API y panel para gestionar reservas.",
    "confidence_pct": 75,
    "phases": [PHASE, PHASE | {"name": "Panel web", "hours": 40, "duration_weeks": 2}],
    "total_hours": 100,
    "total_duration_weeks": 5,
}


def reply(payload: dict | None = None, tool: str = "EstimationResult"):
    return litellm.ModelResponse(
        model="m-1",
        choices=[{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call-1", "type": "function",
                "function": {"name": tool, "arguments": json.dumps(payload or ESTIMATE)},
            }]},
        }],
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )


def err(cls):
    return cls(message="boom", llm_provider="x", model="x")


def script(monkeypatch, behaviours: dict[str, list]):
    """Each provider gets a list of outcomes: an exception to raise or a response."""
    calls: list[dict] = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        outcome = behaviours[kwargs["model"].split("/")[0]].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(litellm, "completion", fake_completion)
    return calls


def providers(calls: list[dict]) -> list[str]:
    return [call["model"].split("/")[0] for call in calls]
