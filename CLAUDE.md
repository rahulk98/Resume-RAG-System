# RAG Resume API

## Project Overview
FastAPI-based RAG (Retrieval-Augmented Generation) system that answers questions
about Rahul Krishnan using indexed documents (resume, CV, project write-ups).
Migrated off Google Gemini to OpenRouter + local embeddings in Aug 2026.

## Architecture
- **Framework**: FastAPI with Uvicorn
- **Embeddings**: local ONNX `BAAI/bge-small-en-v1.5` (384-dim) via `fastembed`
  (llama-index-embeddings-fastembed). Runs in-process, no API cost.
- **LLM**: OpenRouter free models via `llama-index-llms-openrouter` (default
  `openrouter/free`, override with `OPENROUTER_MODEL`).
- **Retrieval**: hybrid BM25 + vector fusion (reciprocal rank), reranked by a
  local ONNX cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`). See `retrieval.py`.
- **Index**: LlamaIndex VectorStoreIndex, persisted to `./index/`, baked into the
  Docker image at build time.
- **Multi-turn**: optional `session_id` on `/query` condenses follow-up questions.
- **Logging**: Google Sheets (gspread) with IP geolocation, fire-and-forget via
  BackgroundTasks.
- **Deployment**: Docker image on GCP Cloud Run.

## Key Files
- `app.py` - API server (`/health`, `/query`, `/query/stream`)
- `retrieval.py` - hybrid retrieve + rerank pipeline (shared by app and evals)
- `build_index.py` - rebuild the vector index from `./docs/` (local embeddings, no key needed)
- `check_index.py` - build-time guard: fails if the shipped index dim != the embedding model
- `evals/` - offline retrieval eval harness (`run_eval.py`, `golden_qa.jsonl`)
- `tests/` - pytest suite (LLM mocked, embeddings real); `pytest -m live` hits real OpenRouter
- `deploy.sh` - one command: reindex, build+push amd64, deploy to Cloud Run, smoke test
- `DOCKERFILE` - uppercase filename; use `docker build -f DOCKERFILE`
- `docs/` - **symlink** to `~/Job Applications/Personal Details/` (source of truth for latest content); not committed
- `index/` - persisted vector index (not committed)

## Environment Variables
- `OPENROUTER_API_KEY` - required for LLM queries
- `OPENROUTER_MODEL` - optional, default `openrouter/free`
- `EMBED_MODEL_NAME` - optional, default `BAAI/bge-small-en-v1.5` (changing it requires rebuilding the index)
- `SHEETS_JSON_KEY` - Google service account JSON (inline, single-line) for Sheets logging
- `PORT` - optional, default 8000

## Deployment
- **Docker image**: `docker.io/rahulk98/resume-rag-system` (versioned tags, never `latest`)
- **Cloud Run**: `resume-rag-system` in `europe-west1`, project `gen-lang-client-0523095196`
- **Cloud Run URL**: https://resume-rag-system-312008307798.europe-west1.run.app
- **Secrets** (GCP Secret Manager): `OPENROUTER_API_KEY`, `sheet-json-key` (mapped to `SHEETS_JSON_KEY`)
- **Memory**: MUST be 2Gi. The local ONNX models push startup to ~560 MiB, and at
  request time (embedding + cross-encoder rerank + LLM client) usage exceeds 1Gi
  (~1.1-1.2 GiB observed), so a 1Gi limit OOMs mid-request and manifests as
  "Generation stopped" on the site. `deploy.sh` sets `--memory=2Gi`.
- **CPU**: `deploy.sh` sets `--cpu=4` with `ONNX_THREADS=4`. The cross-encoder
  reranker is CPU-bound; on 1 vCPU retrieval took ~7-8s (dominating latency), on
  4 vCPU ~2.5s. `ONNX_THREADS` must track `--cpu` (onnxruntime otherwise spawns
  one thread per host core and thrashes the throttled allocation). Both CPU and
  memory bill only during request handling and stay within Cloud Run's free tier
  at personal-site traffic.
- **Google Sheet ID**: `1P3dd_kTPb9NFqn6SZ1kIpaJ0R8_9Cz6fJ0akZhzym5k`

## Container runtime
- This machine does NOT run Docker Desktop. The runtime is **Colima** (`/opt/homebrew/bin/colima`).
- The daemon is not always running. Before any docker build/push: `colima start`
  (idempotent; `docker info` to verify). `colima stop` when done if desired.

## Workflow (one command)
Run `./deploy.sh`. It pre-checks that the OpenRouter secret has a version, confirms
the `docs/` symlink, rebuilds and validates the index, ensures colima and a buildx
builder, cross-builds `linux/amd64` and pushes with a unique `v<date-time>` tag,
grants the runtime service account access to the secret, deploys with the correct
secrets, and smoke-tests `/health`.
- To add or update source docs, edit files in `~/Job Applications/Personal Details/`
  (the symlink target). They flow into the index on the next `deploy.sh` run.
- The Claude Code auto-mode classifier blocks the agent from running
  `gcloud run deploy` and `gcloud secrets delete`. Run `deploy.sh` via `!` in the
  prompt, or run it yourself.

### Cloud Run image gotcha
A plain `docker build` under Colima on Apple Silicon produces a `linux/arm64` OCI
image index with an attestation manifest that Cloud Run rejects
(`manifest type 'application/vnd.oci.image.index.v1+json' must support amd64/linux`).
`deploy.sh` cross-builds amd64 with `--provenance=false --sbom=false` and
`oci-mediatypes=false`, yielding an `application/vnd.docker.distribution.manifest.v2+json`
manifest. Verify with `docker buildx imagetools inspect <ref>`.

## Conventions
- Use `uv` as the package manager (not pip directly). Keep `pyproject.toml` deps in
  sync with `requirements.txt` (the Docker/CI install path).
- Keep startup failures graceful; never crash the app if a single component fails.
- `.gitignore` excludes: `docs/`, `index/`, `.env`, `*.json`.
