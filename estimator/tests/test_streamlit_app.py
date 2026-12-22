"""The Streamlit form, with the HTTP call to the estimation service mocked."""

from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest

from tests.fakes import ESTIMATE

APP = Path(__file__).resolve().parent.parent / "streamlit_app.py"
DESCRIPTION = "Panel web de inventario con usuarios, roles y alertas de stock."


def fake_post(monkeypatch, status=200, body=None, error=None):
    calls = []

    def post(url, json, timeout):
        calls.append((url, {k: v for k, v in json.items() if v is not None}))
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


def answer(**result):
    return {
        "result": ESTIMATE | {"team": [], "risks": ["Pagos"], "phases": [
            phase | {"assumptions": ["Diseño listo"]} for phase in ESTIMATE["phases"]
        ]} | result,
        "prompt_version": "v1", "cached": False, "cache_kind": None, "model": "m-1",
        "provider": "anthropic", "input_tokens": 11, "output_tokens": 7,
        "warnings": ["Se ocultaron datos personales."],
    }


def test_posts_the_typed_request_and_draws_the_structured_answer(monkeypatch):
    calls = fake_post(monkeypatch, body=answer())
    app = submit()

    url, sent = calls[0]
    assert url.endswith("/api/v1/estimate")
    assert sent == {
        "description": DESCRIPTION, "project_type": "web_saas",
        "detail_level": "medium", "output_format": "phases_table",
    }
    text = " ".join(m.value for m in app.markdown)
    assert "| Backend API | 60 | 3 | 80 % |" in text and "Diseño listo" in text
    assert app.warning[0].value == "Se ocultaron datos personales."
    main = {m.label: m.value for m in app.main.metric}
    assert main["Total (horas)"] == "100"
    labels = {m.label: m.value for m in app.sidebar.metric}
    assert (labels["Tokens de entrada"], labels["Tokens de salida"]) == ("11", "7")


def test_an_out_of_scope_answer_is_explained_without_a_table(monkeypatch):
    fake_post(monkeypatch, body=answer(summary="Out of scope: no es software.", phases=[]))
    app = submit()
    assert "no es software" in app.info[0].value
    assert not app.main.metric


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
