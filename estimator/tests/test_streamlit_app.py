"""The Streamlit form, with the HTTP call to the estimation service mocked."""

from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "streamlit_app.py"
DESCRIPTION = "Panel web de inventario con usuarios, roles y alertas de stock."


def fake_post(monkeypatch, status=200, body=None, error=None):
    calls = []

    def post(url, json, timeout):
        calls.append((url, json))
        if error:
            raise error
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    return calls


def submit(description=DESCRIPTION):
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    app.text_area[0].set_value(description)
    app.selectbox[0].set_value("web_saas")
    app.button[0].click().run()
    assert not app.exception
    return app


def test_posts_the_typed_request_and_shows_the_answer_and_metrics(monkeypatch):
    calls = fake_post(monkeypatch, body={
        "text": "Estimación lista", "prompt_version": "v1", "model": "m-1",
        "provider": "anthropic", "input_tokens": 11, "output_tokens": 7,
        "cache_hit": False, "truncated": True, "issues": ["Falta el total estimado."],
    })
    app = submit()

    url, sent = calls[0]
    assert url.endswith("/api/v1/estimate")
    assert sent == {
        "description": DESCRIPTION, "project_type": "web_saas",
        "detail_level": "medium", "output_format": "phases_table",
    }
    assert any("Estimación lista" in m.value for m in app.markdown)
    warnings = " ".join(w.value for w in app.warning)
    assert "incompleta" in warnings and "Falta el total estimado." in warnings
    labels = {m.label: m.value for m in app.sidebar.metric}
    assert (labels["Tokens de entrada"], labels["Tokens de salida"]) == ("11", "7")


def test_a_short_description_is_not_sent(monkeypatch):
    calls = fake_post(monkeypatch)
    app = submit("corta")
    assert not calls
    assert "entre 20 y 2000" in app.error[0].value


def test_an_api_error_is_shown_with_its_detail(monkeypatch):
    fake_post(monkeypatch, status=503, body={"detail": "All LLM providers are unavailable."})
    assert "All LLM providers are unavailable." in submit().error[0].value


def test_an_unreachable_api_says_how_to_start_it(monkeypatch):
    fake_post(monkeypatch, error=httpx.ConnectError("refused"))
    assert "fastapi dev" in submit().error[0].value
