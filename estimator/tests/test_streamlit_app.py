"""Streamlit chat app, with litellm.completion mocked."""

from pathlib import Path
from types import SimpleNamespace

import litellm
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "streamlit_app.py"


def chunk(text=None, finish=None, usage=None):
    choices = (
        [SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason=finish)]
        if usage is None
        else []
    )
    return SimpleNamespace(model="m-1", choices=choices, usage=usage)


def test_chat_shows_history_streamed_answer_and_metrics(monkeypatch):
    monkeypatch.setattr(
        litellm,
        "completion",
        lambda model, **kwargs: iter(
            [
                chunk("Estimación"),
                chunk(" lista"),
                chunk(finish="stop"),
                chunk(usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7)),
            ]
        ),
    )
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception

    app.chat_input[0].set_value("Transcripción de prueba").run()
    assert not app.exception
    roles = [m.name for m in app.chat_message]
    assert roles == ["user", "assistant"]
    assert "Estimación lista" in app.chat_message[1].markdown[0].value
    labels = {m.label: m.value for m in app.sidebar.metric}
    assert labels["Tokens de entrada"] == "11"
    assert labels["Tokens de salida"] == "7"
