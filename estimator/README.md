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

## Streaming endpoint (SSE)

`POST /api/v1/estimate/stream` takes the same body as `/estimate` and answers with
Server-Sent Events, for clients other than Streamlit:

```bash
curl -N -X POST localhost:8000/api/v1/estimate/stream \
  -H 'content-type: application/json' -d '{"transcription": "..."}'
```

- Unnamed events carry a text chunk (`data` is a JSON string).
- `event: meta` arrives once at the end: provider, model, tokens, `finish_reason`,
  `truncated`, `cache_hit`, `issues`.
- `event: error` arrives if the stream breaks after text was already sent.
- A failure before the first chunk, after the provider fallback, is a normal HTTP
  error (429, 503 or 502), because the stream is opened before the response starts.
- A cache hit sends the whole answer as one chunk, followed by `meta`.

## Response cache

Identical requests are answered from an exact-match cache instead of calling the LLM again.
The key is a hash of the transcription, the model and the system prompt (which contains
the CAG examples), so changing the examples invalidates old entries. Entries expire after
24 hours. Truncated answers and answers with validation issues are never stored.

- Without configuration the cache lives in memory (one process, lost on restart).
- Set `REDIS_URL` (for example `redis://localhost:6379/0`) to share it across workers
  and restarts. If Redis is down, requests still work and are simply not cached.
- `CACHE_ENABLED=false` turns it off; `CACHE_TTL_SECONDS` changes the expiry.

The API response has a `cache_hit` field, and the chat sidebar shows hit or miss.

## Logging

Logs are structured (structlog): each event is a record with fields. Console output in
development, JSON when `ENV=production`; `LOG_LEVEL` sets the minimum level.

Every request gets an id (taken from a valid `X-Request-ID` header or generated), bound to
all its logs and returned in the `X-Request-ID` response header. Events per LLM call:
`llm_call_started`, `llm_call_completed` (provider, model, tokens, `cost_usd`, `latency_ms`,
`finish_reason`, `cache_hit`, `fallback_used`, `stream`), `llm_call_failed` (error type and the
action taken: retry, rotate, raise or give_up), `all_providers_failed`, plus `cache_lookup`,
`cache_stored`, `cache_skipped` and `request_completed`.

The transcription text is never logged, only its length.

## Tests

```bash
uv run pytest
```
