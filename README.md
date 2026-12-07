# Lab 1 - LLM Service (Milestone M1)

A small FastAPI service that sits in front of three free LLM providers. Other programs send it a question and it streams the answer back word by word. If one provider is slow or unavailable, it tries the next one. Repeated requests are served from a cache.

Built for the C3 Labs AI Engineering Lab 1 (Milestone M1).

**GitHub repository:** https://github.com/Ascendlabs-webs/itech-lab

**Render URL:** https://itech-lab.onrender.com

**Bonus Vercel chat page:** https://itech-lab-bonus.vercel.app

## What the server does

| Part | Behaviour |
|------|-----------|
| `POST /chat` | Accepts a message and streams the answer as Server-Sent Events, token by token. |
| `POST /extract` | Accepts messy text such as "Rahul paid 500 rupees on 3 Dec" and returns validated JSON: `name`, `amount`, `date`, `currency`. |
| Fallback router | Tries Gemini first, then OpenRouter, then NVIDIA. A 429, timeout, empty response or connection error moves to the next provider. |
| Cache | Identical requests return the saved answer without spending provider quota. Entries expire after one hour by default. |

## API

### `POST /chat`

```bash
curl -N http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Explain what an API is in two sentences."}'
```

Response is an SSE stream of `data: {...}` events:

| Event | Payload |
|-------|---------|
| `meta` | `{type, provider, model, cached}` |
| `delta` | `{type, text}` |
| `done` | `{type, text, provider, model, latency_ms}` |
| `error` | `{type, message}` |

Cached answers replay the same event shape with `cached: true` and no provider call.

You can also send recent conversation turns:

```bash
curl -N http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "And a real-life example?", "history": [{"role": "user", "content": "What is an API?"}, {"role": "assistant", "content": "An API is a contract between programs."}]}'
```

### `POST /extract`

```bash
curl http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"text": "Rahul paid 500 rupees on 3 Dec"}'
```

```json
{
  "success": true,
  "data": {
    "name": "Rahul",
    "amount": 500.0,
    "date": "2026-12-03",
    "currency": "INR"
  },
  "provider": "gemini",
  "model": "gemini-3.5-flash-lite",
  "latency_ms": 1180,
  "attempts": 1,
  "cached": false
}
```

If the model returns invalid JSON, the server sends the validation error back to it once and asks for a corrected object. A second failure returns HTTP 502.

### Other endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/health` | Configured providers, models and cache stats. |
| `GET` | `/cache/stats` | Cache entry count, TTL and capacity. |
| `DELETE` | `/cache` | Clear the cache. |
| `GET` | `/docs` | Interactive OpenAPI documentation. |

## Fallback router

```
request
  |
  v
Gemini  --rate limit / timeout / error-->  OpenRouter  --rate limit / timeout / error-->  NVIDIA
  |                                          |                                        |
  +---------------------- first successful stream -----------------------------------+
```

- Provider order is controlled by `PROVIDER_ORDER` (default `gemini,openrouter,nvidia`). Groq is also built in: set `GROQ_API_KEY` and put `groq` in the order.
- A provider is skipped when its API key is missing.
- The first token must arrive within `FIRST_TOKEN_TIMEOUT_SECONDS` (default 25 s), otherwise the next provider is tried.
- Provider SDK retries are disabled so fallback happens quickly.
- Once a stream has started, the service never switches providers mid-answer; a mid-stream failure is reported as an `error` event.
- If every provider fails, the client receives an `error` event (streaming) or HTTP 503 (extraction).

## Cache

- Key: SHA-256 of the endpoint plus the normalized request (case-folded, whitespace-collapsed message/text and history).
- Value: the complete answer, provider, model and measured latency.
- TTL: `CACHE_TTL_SECONDS` (default 3600). Capacity: `CACHE_MAX_ENTRIES` (default 500).
- Optionally persisted to `CACHE_FILE` (default `cache.json`) so it survives a local restart.
- On the free Render instance the disk is ephemeral and the instance sleeps after 15 minutes, so the cache resets on sleep. This is expected.

## Latency

Measured with `python benchmark.py` (three runs per provider, sequential requests, same prompt for every provider). "Total" is the time until the full non-streamed answer arrived; "first token" is the time until the first streamed chunk.

| Provider | Model | Avg total (s) | Avg first token (s) |
|----------|-------|---------------|---------------------|
| Gemini | `gemini-3.5-flash-lite` | 2.36 | 1.43 |
| OpenRouter | `nvidia/nemotron-3.5-lightning:free` | 3.29 | 3.23 |
| NVIDIA | `nvidia/nemotron-3.5-lightning-30b-a3b` | 3.95 | 3.08 |

Measured on 6 December 2026 from a laptop on a home network, three runs per provider, same prompt for all three providers. All runs succeeded. Re-run `python benchmark.py` to refresh the numbers; the script prints the exact markdown table.

## Project structure

```
main.py              FastAPI app: /chat SSE, /extract, /health, /cache
llm/
  config.py          Environment settings
  providers.py       OpenAI-compatible clients for Gemini, OpenRouter, NVIDIA
  router.py          Fallback, timeouts, streaming and latency tracking
  cache.py           TTL cache with optional JSON persistence
  extract.py         Schema validation and one repair retry
  prompts.py         Chat and extraction prompts
bonus/
  index.html         Vercel chat page
  api/config.js      Serves RENDER_URL from a Vercel env var
tests/               Offline tests for cache, router, extraction and API
benchmark.py         Latency table generator
Dockerfile           Local/container run
render.yaml          Optional Render blueprint
requirements.txt
.env.example
```

## Run locally

Requires Python 3.11.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt

copy .env.example .env         # Windows
# cp .env.example .env         # macOS / Linux
# Put your Gemini / OpenRouter / NVIDIA keys in .env

python -m uvicorn main:app --reload --port 8000
```

Open <http://localhost:8000> for the chat page, or <http://localhost:8000/docs> for the API docs.

### Docker

```bash
docker build -t itech-lab-llm .
docker run --rm -p 8000:8000 --env-file .env itech-lab-llm
```

## Deploy to Render

1. Sign up at <https://render.com> with GitHub.
2. Click **New** -> **Web Service** and pick this repository.
3. Choose the **Free** instance type and the **Python** runtime.
4. Set:
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Add the environment variables:
   - `GEMINI_API_KEY`
   - `OPENROUTER_API_KEY`
   - `NVIDIA_API_KEY`
   - `ALLOWED_ORIGINS` (your Vercel URL, once it exists)
6. Deploy. The first request after 15 minutes of inactivity takes about a minute while the free instance wakes up.

`render.yaml` is an optional blueprint that creates the same service. If you use it, fill the secret values in the Render dashboard; they are marked `sync: false`.

Never commit `.env` or API keys. They belong in the Render dashboard only.

## Bonus: Vercel chat page

1. In Vercel, create a project from this repository and set **Root Directory** to `bonus`.
2. Add an environment variable `RENDER_URL` with your Render service URL.
3. Deploy.
4. Copy the Vercel URL into the Render environment variable `ALLOWED_ORIGINS` (comma separated if you also need `http://localhost:8000`) and redeploy the Render service.

The page reads the Render URL through `/api/config`, so it is never hard-coded in the browser. While the free Render instance is waking up, the page shows "Waking up the server, please wait...". The page never contains an API key; all provider calls happen on Render.

## Tests

```bash
python -m pytest tests -v
```

The tests are offline: provider calls are faked, so no API keys or network are needed.

## Known limitations

- Free providers can be slow, rate limited or offline; the fallback chain exists precisely for that.
- The cache is per instance and its disk is ephemeral on free Render. It is a quota saver, not a database.
- No authentication or per-user rate limiting. Add both before exposing the service beyond a demo.
- Only the last 10 history messages are forwarded, each capped at 4,000 characters.
- SQLite and the original Data Agent app are not part of this repository; this is the standalone Lab 1 service.

## Tech stack

| Layer | Technology |
|-------|-----------|
| Server | Python 3.11, FastAPI, Uvicorn |
| LLMs | Gemini, OpenRouter, NVIDIA through OpenAI-compatible endpoints |
| Streaming | Server-Sent Events |
| Validation | Pydantic |
| Cache | In-process TTL store with JSON persistence |
| Deployment | Render (Dockerfile included), Vercel for the bonus page |
| Tests | pytest |
