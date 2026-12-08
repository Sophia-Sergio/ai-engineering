# estimador-cag

FastAPI project (LIDR AI Engineering). LLM calls go through LiteLLM, so the provider
(Anthropic or OpenAI) is configuration, with automatic fallback between them.

```bash
uv sync
cp .env.example .env   # add your API keys
uv run fastapi dev app/main.py
```

## Chat interface (Streamlit)

```bash
uv run streamlit run streamlit_app.py
```

Paste a meeting transcription in the chat and the estimation is streamed as it is
generated. It uses the same service, system prompt and CAG examples as the API
endpoint. The sidebar shows the active system prompt, the static CAG examples and
the metrics of the last call (model, input and output tokens, response time).

Start it from the folder that contains `.env`: API keys are read from there and are
never in the code.

## Tests

```bash
uv run pytest
```
