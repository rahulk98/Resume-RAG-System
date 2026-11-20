# RAG Resume API

## Project Overview
FastAPI-based RAG (Retrieval-Augmented Generation) system that answers questions
about Rahul Krishnan using indexed documents (resume, CV, project write-ups).
Migrated off Google Gemini to OpenRouter + local embeddings in Aug 2026.

## Architecture
- **Framework**: FastAPI with Uvicorn
- **Embeddings**: local ONNX `BAAI/bge-small-en-v1.5` (384-dim) via `fastembed`
  (llama-index-embeddings-fastembed). Runs in-process, no API cost.
- **LLM**: OpenRouter via `llama-index-llms-openrouter` (default
  `google/gemma-4-31b-it`, override with `OPENROUTER_MODEL`). The account enforces
  zero data retention, so a model needs ZDR endpoints (`gemini-2.5-flash-lite` has none).
- **Retrieval**: hybrid BM25 + vector fusion (reciprocal rank), reranked by a
  local ONNX cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`). See `retrieval.py`.
- **Index**: LlamaIndex VectorStoreIndex, persisted to `./index/`, baked into the
  Docker image at build time.
- **Multi-turn**: optional `session_id` on `/query` condenses follow-up questions.
- **Logging**: Google Sheets (gspread) with IP geolocation, fire-and-forget via
  BackgroundTasks.
- **Deployment**: Docker container on personal-box (VPS), behind Caddy at https://rag.rahulkrishnan.me.

## Key Files
- `app.py` - API server (`/health`, `/query`, `/query/stream`)
- `retrieval.py` - hybrid retrieve + rerank pipeline (shared by app and evals)
- `build_index.py` - rebuild the vector index from `./docs/` (local embeddings, no key needed)
- `check_index.py` - build-time guard: fails if the shipped index dim != the embedding model
- `evals/` - offline retrieval eval harness (`run_eval.py`, `golden_qa.jsonl`)
- `tests/` - pytest suite (LLM mocked, embeddings real); `pytest -m live` hits real OpenRouter
- `deploy.sh` - one command: reindex, build+push amd64, restart on personal-box, smoke test
- `DOCKERFILE` - uppercase filename; use `docker build -f DOCKERFILE`
- `docs/` - **symlink** to `~/Personal-Details/` (git: rahulk98/Personal-Details) (source of truth for latest content); not committed
- `index/` - persisted vector index (not committed)

## Environment Variables
- `OPENROUTER_API_KEY` - required for LLM queries
- `OPENROUTER_MODEL` - optional, default `google/gemma-4-31b-it` (must have ZDR endpoints)
- `EMBED_MODEL_NAME` - optional, default `BAAI/bge-small-en-v1.5` (changing it requires rebuilding the index)
- `SHEETS_JSON_KEY` - Google service account JSON (inline, single-line) for Sheets logging
- `PORT` - optional, default 8000

## Deployment
- **Docker image**: `docker.io/rahulk98/resume-rag-system` (versioned tags, never `latest`)
- **Host**: `personal-box` (public IP 23.95.32.131, also on Tailscale), compose stack in
  `/opt/web` (`caddy`, `rag`, `umami`, `umami-db`). The running tag is `RAG_TAG` in
  `/opt/web/.env`. Caddy serves https://rag.rahulkrishnan.me and auto-renews TLS.
- **Secrets**: `/opt/web/rag.env` on the box (`OPENROUTER_API_KEY`, `SHEETS_JSON_KEY`).
  Originals stay in GCP Secret Manager (`OPENROUTER_API_KEY`, `sheet-json-key`).
- **Resources**: the box has 2 vCPU, 2.9 GiB RAM + 2 GiB swap; compose sets
  `ONNX_THREADS=2` to match the cores. Request-time memory peaks around 1.1-1.2 GiB.
- **Google Sheet ID**: `1P3dd_kTPb9NFqn6SZ1kIpaJ0R8_9Cz6fJ0akZhzym5k`

## Container runtime
- This machine does NOT run Docker Desktop. The runtime is **Colima** (`/opt/homebrew/bin/colima`).
- The daemon is not always running. Before any docker build/push: `colima start`
  (idempotent; `docker info` to verify). `colima stop` when done if desired.

## Workflow (one command)
Run `./deploy.sh`. It checks that `rag.env` on the box holds the OpenRouter key,
confirms the `docs/` symlink, rebuilds and validates the index, ensures colima and a
buildx builder, cross-builds `linux/amd64` and pushes with a unique `v<date-time>` tag,
sets `RAG_TAG` on the box, pulls and restarts the `rag` service, and smoke-tests `/health`.
- To add or update source docs, edit files in `~/Personal-Details/` (git: rahulk98/Personal-Details)
  (the symlink target). They flow into the index on the next `deploy.sh` run.

### amd64 image gotcha
A plain `docker build` under Colima on Apple Silicon produces a `linux/arm64` OCI
image index with an attestation manifest that won't run on the amd64 box (Cloud Run also rejected it)
(`manifest type 'application/vnd.oci.image.index.v1+json' must support amd64/linux`).
`deploy.sh` cross-builds amd64 with `--provenance=false --sbom=false` and
`oci-mediatypes=false`, yielding an `application/vnd.docker.distribution.manifest.v2+json`
manifest. Verify with `docker buildx imagetools inspect <ref>`.

## Conventions
- Use `uv` as the package manager (not pip directly). Keep `pyproject.toml` deps in
  sync with `requirements.txt` (the Docker/CI install path).
- Keep startup failures graceful; never crash the app if a single component fails.
- `.gitignore` excludes: `docs/`, `index/`, `.env`, `*.json`.
