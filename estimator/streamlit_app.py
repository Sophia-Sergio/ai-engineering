"""Form interface for the estimator (Streamlit).

Run the API first, then this app:

    uv run fastapi dev app/main.py
    uv run streamlit run streamlit_app.py

The user fills in parameters, not a prompt: the form builds an EstimationRequest
and posts it to the service, which composes the prompt from its templates.
"""

import time

import httpx
import streamlit as st
from pydantic import ValidationError

from app.config import settings
from app.prompts.loader import render_estimation_prompt
from app.schemas import DetailLevel, EstimationRequest, OutputFormat, ProjectType

URL = f"{settings.api_url.rstrip('/')}/api/v1/estimate"
TIMEOUT_SECONDS = 120.0  # the service may retry and fall back to another provider

PROJECT_TYPES = {
    ProjectType.MOBILE_APP: "App móvil",
    ProjectType.WEB_SAAS: "Web / SaaS",
    ProjectType.INTERNAL_TOOL: "Herramienta interna",
    ProjectType.DATA_PIPELINE: "Pipeline de datos",
}
DETAIL_LEVELS = {
    DetailLevel.SUMMARY: "Resumen",
    DetailLevel.MEDIUM: "Medio",
    DetailLevel.DETAILED: "Detallado",
}
OUTPUT_FORMATS = {
    OutputFormat.PHASES_TABLE: "Tabla por fases",
    OutputFormat.LINE_ITEMS: "Lista de tareas",
    OutputFormat.NARRATIVE: "Texto narrativo",
}


def request_estimation(request: EstimationRequest) -> dict:
    """POST the request to the service. Raises RuntimeError with a message for the user."""
    try:
        response = httpx.post(URL, json=request.model_dump(mode="json"), timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json()["detail"]
        except (ValueError, KeyError):
            detail = exc.response.text
        raise RuntimeError(f"El servicio respondió {exc.response.status_code}: {detail}") from exc
    except httpx.ConnectError as exc:
        raise RuntimeError(
            f"No se pudo conectar con {URL}. Arranca el servicio con "
            "`uv run fastapi dev app/main.py`."
        ) from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Falló la llamada al servicio: {exc}") from exc
    return response.json()


st.set_page_config(page_title="Estimador CAG", page_icon="📐", layout="wide")
st.title("Estimador de software")
st.caption("Describe el proyecto, elige cómo quieres la estimación y genera.")

# Streamlit re-runs the whole script on every interaction, so the last answer
# lives in session_state.
st.session_state.setdefault("last", None)

with st.form("estimation"):
    description = st.text_area(
        "Descripción del proyecto",
        height=180,
        max_chars=2000,
        placeholder="Qué hay que construir, para quién y con qué restricciones (mínimo 20 caracteres).",
    )
    project_type = st.selectbox(
        "Tipo de proyecto", list(PROJECT_TYPES), format_func=PROJECT_TYPES.get
    )
    detail_level = st.radio(
        "Nivel de detalle", list(DETAIL_LEVELS), index=1,
        format_func=DETAIL_LEVELS.get, horizontal=True,
    )
    output_format = st.selectbox(
        "Formato de salida", list(OUTPUT_FORMATS), format_func=OUTPUT_FORMATS.get
    )
    submitted = st.form_submit_button("Generar estimación", type="primary")

if submitted:
    try:
        request = EstimationRequest(
            description=description.strip(),
            project_type=project_type,
            detail_level=detail_level,
            output_format=output_format,
        )
    except ValidationError:
        st.session_state.last = None
        st.error("La descripción debe tener entre 20 y 2000 caracteres.")
    else:
        started = time.perf_counter()
        try:
            with st.spinner("Generando la estimación..."):
                response = request_estimation(request)
        except RuntimeError as exc:
            st.session_state.last = None
            st.error(str(exc))
        else:
            st.session_state.last = {
                "request": request.model_dump(mode="json"),
                "response": response,
                "seconds": time.perf_counter() - started,
            }

last = st.session_state.last
if last:
    response = last["response"]
    if response["truncated"]:
        st.warning("La respuesta se cortó por el límite de tokens de salida; está incompleta.")
    if response["issues"]:
        st.warning("Revisa la estimación:\n\n" + "\n".join(f"- {i}" for i in response["issues"]))
    st.markdown(response["text"])

with st.sidebar:
    st.header("Última llamada")
    if not last:
        st.write("Todavía no hay llamadas.")
    else:
        response = last["response"]
        st.write(f"**Modelo:** `{response['model']}` ({response['provider']})")
        st.write(f"**Versión del prompt:** `{response['prompt_version']}`")
        col_in, col_out = st.columns(2)
        col_in.metric("Tokens de entrada", response["input_tokens"])
        col_out.metric("Tokens de salida", response["output_tokens"])
        st.metric("Tiempo de respuesta", f"{last['seconds']:.1f} s")
        st.write("**Caché:** " + ("acierto, no se llamó al LLM" if response["cache_hit"] else "fallo, se llamó al LLM"))

        # Rendered from the templates on this machine, so it matches the service's
        # prompt as long as both run the same code.
        system, user = render_estimation_prompt(
            EstimationRequest(**last["request"]), response["prompt_version"]
        )
        with st.expander("System prompt (solo lectura)"):
            st.code(system, language="markdown")
        with st.expander("Mensaje de usuario"):
            st.code(user, language="markdown")
