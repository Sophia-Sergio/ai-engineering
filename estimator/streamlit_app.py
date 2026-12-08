"""Chat interface for the estimator (Streamlit).

Run with:  uv run streamlit run streamlit_app.py

Paste a meeting transcription and the estimation is streamed as it is generated.
It reuses the same service as the FastAPI endpoint, so the system prompt, the CAG
examples, the provider choice and the fallback policy are the ones configured in
`.env` (API keys are never in the code).
"""

import time

import uuid

import streamlit as st
import structlog

from app.config import settings
from app.logging_config import configure_logging
from app.services import llm_service

configure_logging()

st.set_page_config(page_title="Estimador CAG", page_icon="💬", layout="wide")
st.title("Estimador de software")
st.caption("Pega la transcripción de una reunión y recibirás una estimación.")

# Streamlit re-runs the whole script on every interaction, so anything that must
# survive between messages lives in session_state.
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_call" not in st.session_state:
    st.session_state.last_call = None

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if transcription := st.chat_input("Pega aquí la transcripción de la reunión"):
    st.session_state.messages.append({"role": "user", "content": transcription})
    with st.chat_message("user"):
        st.markdown(transcription)

    # One id per chat message, so all the log lines of one estimation can be grouped.
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=uuid.uuid4().hex[:12], source="streamlit")

    with st.chat_message("assistant"):
        started = time.perf_counter()
        try:
            # Each transcription is an independent estimation (as in the endpoint):
            # only this message goes to the model, together with the CAG context.
            stream = llm_service.stream_estimation(transcription)
            text = st.write_stream(iter(stream))
        except Exception as exc:  # shown in the chat instead of a stack trace
            text = f"No se pudo generar la estimación: {exc}"
            st.error(text)
            stream = None
        elapsed = time.perf_counter() - started
        if stream is not None and stream.truncated:
            st.warning(
                "La respuesta se cortó por el límite de tokens de salida "
                f"({llm_service.MAX_TOKENS}); la estimación puede estar incompleta."
            )

    st.session_state.messages.append({"role": "assistant", "content": text})
    if stream is not None:
        st.session_state.last_call = {
            "provider": stream.provider,
            "model": stream.model,
            "input_tokens": stream.input_tokens,
            "output_tokens": stream.output_tokens,
            "seconds": elapsed,
            "cache_hit": stream.cache_hit,
        }

# The sidebar is drawn last so it already shows the metrics of the call above.
with st.sidebar:
    st.header("Contexto del modelo")
    st.caption(f"Proveedor configurado: `{settings.llm_provider}`")

    st.subheader("Última llamada")
    call = st.session_state.last_call
    if call is None:
        st.write("Todavía no hay llamadas.")
    else:
        st.write(f"**Modelo:** `{call['model']}` ({call['provider']})")
        col_in, col_out = st.columns(2)
        col_in.metric("Tokens de entrada", call["input_tokens"])
        col_out.metric("Tokens de salida", call["output_tokens"])
        st.metric("Tiempo de respuesta", f"{call['seconds']:.1f} s")
        st.write("**Caché:** " + ("acierto, no se llamó al LLM" if call["cache_hit"] else "fallo, se llamó al LLM"))

    with st.expander("System prompt activo (solo lectura)"):
        st.code(llm_service.SYSTEM_INSTRUCTIONS, language="markdown")
        st.code(llm_service.RULES, language="markdown")

    with st.expander(f"Contexto estático CAG ({len(llm_service.prepared_examples())} ejemplos)"):
        for i, ex in enumerate(llm_service.prepared_examples(), start=1):
            st.markdown(f"**Ejemplo {i}**")
            st.markdown(f"**Resumen de la reunión:**\n{ex['meeting_summary']}")
            st.markdown(f"**Estimación:**\n{ex['estimation']}")
            st.divider()
