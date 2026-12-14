# Lab 1 & Lab 2 - LLM + Chat With Your Document Service (Milestones M1 & M2)

A FastAPI service built for C3 Labs AI Engineering (Milestones M1 & M2). It sits in front of free LLM providers with automatic fallback and caching (Lab 1), and adds a full **RAG document Q&A pipeline** (`POST /answer`) with hybrid search, reranking, score gating, grounded page citations, evaluation harness, and a GitHub Actions CI eval gate (Lab 2).

**Render URL:** https://itech-lab.onrender.com

**Bonus Vercel chat page:** https://itech-lab-bonus.vercel.app

## Lab 2: RAG Pipeline

![Lab 2 RAG Pipeline](docs/pipeline.png)

Steps 1–3 (parsing, chunking, embedding) run locally on your laptop using `requirements-ingest.txt` so heavy PDF/OCR libraries never hit Render's 512 MB memory limit. Render installs only the lightweight `requirements.txt` and runs steps 4–7 (hybrid search, reranking, score gate, grounded answering).

## What the server does

| Part | Behaviour |
|------|-----------|
| `POST /answer` | **Lab 2:** Answers questions from your indexed documents with `[p.N]` citations. Rewrites follow-up questions, runs hybrid search (BM25 + vector + RRF) for top 20, reranks to top 5, gates low-confidence queries with `"I don't know"` without calling the LLM, builds citations strictly from retrieved chunks, and caches by the rewritten question. |
| `POST /chat` | **Lab 1:** Accepts a message and streams the answer as Server-Sent Events, token by token. |
| `POST /extract` | **Lab 1:** Accepts messy text such as `"Rahul paid 500 rupees on 3 Dec"` and returns validated JSON: `name`, `amount`, `date`, `currency`. |
| Fallback router | Tries Gemini first, then OpenRouter, then NVIDIA. A 429, timeout, empty response, or connection error moves to the next provider. |
| Cache | Identical requests (and identical rewritten `/answer` questions) return the saved answer without spending provider quota. Entries expire after one hour by default. |

## API

### `POST /answer`

```bash
curl http://localhost:8000/answer \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What about its credits?",
    "history": [
      {"role": "user", "content": "What is 24BSMA201 about?"},
      {"role": "assistant", "content": "It is a maths course ... [p.12]"}
    ]
  }'
```

Response:

```json
{
  "answer": "It has 4 credits [p.12].",
  "found": true,
  "citations": [
    {"source": "file.pdf", "page": 12, "quote": "..."}
  ]
}
```

When the best rerank score is below `RERANK_THRESHOLD` (or the chunks do not hold the answer), the server returns:

```json
{
  "answer": "I don't know. I could not find this in the document.",
  "found": false,
  "citations": []
}
```

### `POST /chat`

```bash
curl -N http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Explain what an API is in two sentences."}'
```

Response is an SSE stream of `data: {...}` events (`meta`, `delta`, `done`, `error`).

### `POST /extract`

```bash
curl http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"text": "Rahul paid 500 rupees on 3 Dec"}'
```

### Other endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/health` | Configured providers, models, cache stats, and indexed RAG chunk count. |
| `GET` | `/cache/stats` | Cache entry count, TTL and capacity. |
| `DELETE` | `/cache` | Clear the cache. |
| `GET` | `/docs` | Interactive OpenAPI documentation. |

## Lab 2: Ingestion & Parser Comparison

Place your public domain PDF(s) (containing normal text, a table page, and a scanned page) inside `docs/`, then run on your laptop:

```bash
pip install -r requirements-ingest.txt
python -m ingest.compare_parsers docs/your_file.pdf --text-page 1 --table-page 2 --scan-page 3
python ingest.py docs/
```

The unified parser (`ingest/parser.py`) automatically routes each page:
- **Scanned pages (< 20 words extracted):** Gemini Vision (`VISION_MODEL`), with Tesseract OCR fallback.
- **Table pages:** `pdfplumber` extracts each table intact as a single Markdown chunk (never split in the middle).
- **Normal text pages:** `PyMuPDF` split into ~120-word chunks with 30-word overlap and a `Document | Section | Page` header.
- **Quality check (`ingest/chunker.py`):** Any chunk whose title is only a number or has fewer than 3 letters is flagged `needs_review: true` (`"needs a person to check"`) without hiding it.
- **Clean re-indexing:** `ingest.py` deletes old vectors (`store.reset()`) before embedding so vectors from different models never mix.

### Parser comparison table

> Run `python -m ingest.compare_parsers ...` on your domain PDF and replace the placeholder rows below with your observed outputs.

| Page type | Tool | What came out | What was wrong |
|-----------|------|---------------|----------------|
| Text | PyMuPDF | _[Paste sample output from your PDF]_ | _[Note any issues or "Clean"]_ |
| Text | pdfplumber | _[Paste sample output from your PDF]_ | _[Note any issues]_ |
| Table | PyMuPDF | _[Paste sample output from your PDF]_ | _[e.g., Lost column alignment]_ |
| Table | pdfplumber | _[Paste sample output from your PDF]_ | _[e.g., Intact Markdown table]_ |
| Scan | Tesseract OCR | _[Paste sample output from your PDF]_ | _[e.g., OCR typos on low-DPI text]_ |
| Scan | Gemini Vision | _[Paste sample output from your PDF]_ | _[Verified manually against scan]_ |

## Lab 2: Evaluation (Baseline vs Improved)

Populate `golden.json` with 30 questions from your domain documents (12 `text`, 6 `table`, 6 `scan`, 6 `unanswerable`), then run:

```bash
python eval.py
```

This compares **Baseline** (vector search only, no gate, no rewrite) against **Improved** (hybrid BM25 + vector + RRF, rerank, score gate, follow-up rewrite) using a separate judge model and writes `report.md`.

| Number in report.md | Baseline | Improved |
|---------------------|----------|----------|
| Right page in the top 5 (of 24 answerable) | _[From `report.md`]_ | _[From `report.md`]_ |
| Right page cited in the answer | _[From `report.md`]_ | _[From `report.md`]_ |
| Answer correct (judge or exact match) | _[From `report.md`]_ | _[From `report.md`]_ |
| Correct "I don't know" on unanswerable questions (of 6) | _[From `report.md`]_ | _[From `report.md`]_ |
| Wrong "I don't know" on answerable questions (of 24) | _[From `report.md`]_ | _[From `report.md`]_ |
| Median seconds and p95 seconds | _[From `report.md`]_ | _[From `report.md`]_ |
| Tokens and cost per question | _[From `report.md`]_ | _[From `report.md`]_ |

## Lab 2: CI Eval Gate (GitHub Actions)

`.github/workflows/eval.yml` runs on every push:
1. Installs `requirements.txt`
2. Runs `pytest -q`
3. Runs `python eval.py --n 10 --min-score 0.70` (exits with code `1` if the score drops below `0.70`)

Add `NVIDIA_API_KEY` and `GEMINI_API_KEY` (and `DATABASE_URL` if using Postgres) under **GitHub -> Settings -> Secrets and variables -> Actions**.

### CI Screenshots

> After pushing a passing run and an intentional failing run, save screenshots to `docs/ci-green.png` and `docs/ci-red.png`.

- **Green run:** `docs/ci-green.png`
- **Red run (intentional prompt break):** `docs/ci-red.png`

## Lab 1 Latency Benchmark

Measured with `python benchmark.py` (three runs per provider, sequential requests, same prompt for every provider):

| Provider | Model | Avg total (s) | Avg first token (s) |
|----------|-------|---------------|---------------------|
| Gemini | `gemini-3.5-flash-lite` | 2.36 | 1.43 |
| OpenRouter | `nvidia/nemotron-3.5-lightning:free` | 3.29 | 3.23 |
| NVIDIA | `nvidia/nemotron-3.5-lightning-30b-a3b` | 3.95 | 3.08 |

## Project structure

```
main.py                    FastAPI app: /answer, /chat SSE, /extract, /health, /cache
llm/
  config.py                Centralized model registry & environment settings
  providers.py             OpenAI-compatible clients with token usage tracking
  router.py                Fallback, timeouts, streaming, and latency tracking
  cache.py                 TTL cache with optional JSON persistence
  extract.py               Schema validation and one repair retry
  prompts.py               Chat, extraction, follow-up rewrite, and RAG prompts
rag/
  embeddings.py            NVIDIA NIM / Gemini embedding client
  store.py                 LocalVectorStore (chunks.json + vectors.npy) & PgVectorStore
  search.py                Pure-Python BM25, vector cosine search, and RRF fusion
  rerank.py                NVIDIA Rerank API client with lexical fallback
  pipeline.py              End-to-end /answer pipeline (rewrite, retrieve, rerank, gate, cite)
ingest/
  parser.py                Smart page router (PyMuPDF, pdfplumber, Gemini Vision / Tesseract)
  chunker.py               120-word/30-overlap chunker, intact tables, title quality check
  compare_parsers.py       CLI to compare parsers across text, table, and scan pages
ingest.py                  Laptop CLI to parse, chunk, reset old vectors, and embed PDFs
eval.py                    30-question Baseline vs Improved evaluator & CI --min-score gate
golden.json                30-question golden set (12 text, 6 table, 6 scan, 6 unanswerable)
report.md                  Generated evaluation report
.github/workflows/eval.yml GitHub Actions CI with pytest + 10-question eval gate
tests/                     Offline unit and integration tests for Lab 1 + Lab 2
requirements.txt           Lightweight Render / CI runtime dependencies
requirements-ingest.txt    Laptop-only PDF parsing & OCR dependencies
```

## Run locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
cp .env.example .env           # Fill in GEMINI_API_KEY / NVIDIA_API_KEY

python -m uvicorn main:app --reload --port 8000
```

## Tests

```bash
python -m pytest tests -v
```
