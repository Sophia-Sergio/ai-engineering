# estimador-cag

FastAPI project (LIDR AI Engineering). LLM calls go through LiteLLM, so the provider
(Anthropic or OpenAI) is configuration, with automatic fallback between them.

```bash
uv sync
cp .env.example .env   # add your API keys
uv run fastapi dev app/main.py
```

## Form interface (Streamlit)

Run the API and, in a second terminal, the form:

```bash
uv run fastapi dev app/main.py
uv run streamlit run streamlit_app.py
```

The form sends a typed request to `POST /api/v1/estimate` and draws the structured answer as a
phase table, a task list or prose. Set `API_URL` if the API is not on `http://localhost:8000`.

## Request and response

```bash
curl -X POST 'localhost:8000/api/v1/estimate?prompt_version=v1' -H 'content-type: application/json' -d '{
  "description": "Mobile app with login, chat and push notifications.",
  "project_type": "mobile_app",
  "detail_level": "medium",
  "output_format": "phases_table"
}'
```

- `description`: 20 to 2000 characters.
- `project_type`: `mobile_app`, `web_saas`, `internal_tool`, `data_pipeline`.
- `detail_level`: `summary`, `medium`, `detailed`.
- `output_format`: `phases_table`, `line_items`, `narrative`.
- `reference_projects` (optional, up to 5): `{"name", "description", "hours"}`.
- `?prompt_version=`: `v1` (default) or `v2`.

The answer has `result` (summary, confidence, phases, totals, team, risks), `prompt_version`,
`cached`, `cache_kind`, `model`, `provider`, tokens and `warnings`.

| Status | Meaning |
|---|---|
| 400 | An input guardrail rejected the text (`detail.reason`: `prompt_injection`, `pii`, `moderation`) |
| 422 | The request does not match the schema |
| 429 / 503 | Every provider is rate limited / unavailable |
| 502 | Provider error, or no valid estimate after 3 attempts |

## Pipeline

1. Input guardrails.
2. Exact-match cache.
3. Semantic cache.
4. Render the versioned prompt.
5. Model call through LiteLLM and Instructor, with provider fallback.
6. Output guardrails: redact personal data, then the judge.
7. Store in both caches, unless the judge rejected the answer.

## Prompts

Prompts live in `app/prompts/estimation/<version>/` and `app/prompts/judge/<version>/`, rendered
by `app/prompts/loader.py`. Change a prompt by adding a version, not by editing one in use.
Each render logs the version and a hash of the result, never the text. The reference
estimations come from `app/context/examples.py`, cleaned by the preprocessing layer.

## Structured output

`EstimationResult` (`app/schemas.py`) is the contract with the model. Its validator checks that
hours add up, the calendar is possible and low confidence is declared as `Out of scope:`.
An answer that breaks a rule is sent back to the model, up to 3 attempts in total.
Calls use the providers' native structured outputs, so the shape is constrained at generation time.

## Guardrails

| Check | When it fires |
|---|---|
| Prompt injection patterns, personal data, OpenAI moderation | Reject (400) |
| Schema and business rules | Ask the model again |
| Personal data in the answer | Redact and warn |
| LLM judge | Log (default), or replace with an out of scope answer |

The patterns are heuristics with false positives and false negatives. Set `GUARDRAILS_MODE=log`
to record violations without blocking while tuning them. Moderation needs `OPENAI_API_KEY`;
if the API fails or there is no key, the request goes on and `moderation_unavailable` is logged.
`JUDGE_MODE` is `off`, `log` or `block`. `log` and `block` add a model call per new estimate.
An answer the judge rejects is never cached.

## Caches

- **Exact**: same user message, model and system prompt. In memory, or Redis with `REDIS_URL`.
- **Semantic**: a description that means the same, within the same prompt version, model,
  parameters and reference projects. Needs `OPENAI_API_KEY` for embeddings and Redis with
  vector search:

```bash
docker compose up -d
export REDIS_URL=redis://localhost:6379/0
```

The semantic cache starts in **log only** mode: it logs `semantic_cache_lookup` with the
similarity and never serves a hit. Once the scores look right, set
`SEMANTIC_CACHE_LOG_ONLY=false`; the threshold is `SEMANTIC_CACHE_THRESHOLD` (0.92).
Entries expire after `CACHE_TTL_SECONDS`. A Redis or embedding failure never breaks a request.

## Logging

Logs are structured (structlog): each event is a record with fields. Console output in
development, JSON when `ENV=production`; `LOG_LEVEL` sets the minimum level.

Every request gets an id (taken from a valid `X-Request-ID` header or generated), bound to
all its logs and returned in the `X-Request-ID` response header. Events include `prompt_rendered`, `llm_call_started`, `llm_call_completed` (provider, model,
tokens, `cost_usd`, `latency_ms`, `fallback_used`), `llm_call_failed`, `llm_answer_invalid` (a retry, with the rule it broke), `cache_hit`,
`semantic_cache_lookup`, `input_guardrail_triggered`, `judge_verdict` and `request_completed`.

The prompt text is never logged, only its length.

## Tests

```bash
uv run pytest
```

The model, the moderation API and the vector index are faked, so tests need no keys or Redis.
GitHub Actions runs them on every pull request that touches `estimator/`.
