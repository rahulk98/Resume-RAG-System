## RAG Resume API

### Live
Hosted and running at [rahul-krishnan.is-a.dev](https://rahul-krishnan.is-a.dev).

### Overview
Retrieval-Augmented Generation (RAG) API that indexes documents in `docs/` and answers questions using LlamaIndex. The LLM runs on OpenRouter's free-model router (`openrouter/free`) and embeddings run locally with fastembed (`BAAI/bge-small-en-v1.5`, ONNX) — so there are no per-query API charges. FastAPI provides `/health`, `/query`, and `/query/stream` endpoints. Containerized with Docker and deployed as an API on GCP Free tier.

### Prerequisites
- **Python**: 3.12+
- **Environment**: `OPENROUTER_API_KEY` set (in shell or `.env`) — get a free key at [openrouter.ai](https://openrouter.ai)
  - Optional: `OPENROUTER_MODEL` to pin a specific model (default `openrouter/free`, which auto-routes to an available free model). Note: do **not** use `openrouter/auto:free` — it does not restrict routing to free models and can incur charges.
  - Optional: `EMBED_MODEL_NAME` to change the local embedding model (default `BAAI/bge-small-en-v1.5`). Changing it requires rebuilding the index.
  - Optional Sheets logging: set `SHEETS_JSON_KEY` (service-account JSON)

> **Migrating from the Gemini version?** The embedding model changed (3072-dim Gemini → 384-dim local BGE), so the old persisted index is incompatible. This is handled automatically: at startup the app detects the dimension mismatch and rebuilds the index from `docs/` (the Docker image now includes `docs/` for this). You can also rebuild manually with `python build_index.py` — no API key needed for indexing, since embeddings run locally.

### Quickstart
```bash
# Install dependencies
pip install -r requirements.txt

# Add your documents to ./docs, then build and persist the index to ./index
python build_index.py

# Start the API server
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

### API
- **GET `/health`** → `{ "status": "ok", "model_loaded": boolean }`
- **POST `/query`**
  - Request body:
```json
{ "query": "Tell me about Rahul in 2 sentences.", "top_k": 5 }
```
  - Response body:
```json
{ "query": "...", "answer": "..." }
```

### Docker
```bash
# Build
docker build -t rag-resume-api .

# Run
docker run -e OPENROUTER_API_KEY=YOUR_KEY -p 8000:8000 rag-resume-api
```

### Tests
```bash
pip install pytest httpx
pytest tests/ -v
```
The suite mocks the LLM, so no API key or network is needed. To also run the live OpenRouter smoke test, set `OPENROUTER_API_KEY` and run `pytest tests/ -v -m live`.

### Screenshots
![Screenshot 1](screenshots/ss1.jpg)
![Screenshot 2](screenshots/ss2.jpg)
