from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from pydantic import BaseModel
from typing import Optional
import os
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from dotenv import load_dotenv
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.llms.openrouter import OpenRouter
from llama_index.core import StorageContext, load_index_from_storage

import retrieval
from contextlib import asynccontextmanager
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import gspread
from google.oauth2.service_account import Credentials
import httpx

load_dotenv()


SHEET_ID = "1P3dd_kTPb9NFqn6SZ1kIpaJ0R8_9Cz6fJ0akZhzym5k"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_models_and_index()
    init_sheets_client()
    yield


app = FastAPI(title="RAG Resume API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://rahul-krishnan.is-a.dev",
        "https://rahulk98.github.io",
        "http://localhost:8001",
    ],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    allow_credentials=False,
    max_age=86400,
)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    print("WARNING: OPENROUTER_API_KEY not found in environment. RAG queries will not work.")

# configuration
INDEX_PERSIST_DIR = "./index"
DOCS_DIR = "./docs"
# Local ONNX embedding model (no API cost). Changing this requires rebuilding the index.
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "BAAI/bge-small-en-v1.5")
# OpenRouter model; override with OPENROUTER_MODEL. A cheap, reliable paid model
# with strong instruction-following/RAG grounding. The ":nitro" suffix routes to
# the highest-throughput provider (measured ~0.3s TTFT vs ~0.5s unrouted). The old
# "openrouter/free" auto-router frequently hung or returned an empty/truncated stream.
LLM_MODEL_NAME = os.getenv("OPENROUTER_MODEL", "google/gemini-2.5-flash-lite:nitro")

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions about Rahul Krishnan based on his resume, "
    "CV, and project documents. Be concise, professional, and friendly. "
    "If the provided context doesn't contain enough information to answer, say so honestly. "
    "Do not make up information that isn't in the documents."
)


# global objects
index = None
embed_model = None
llm = None
sheets_worksheet = None
retriever = None
reranker = None

# Rate limiting: max 10 requests per IP per minute
RATE_LIMIT = 10
RATE_WINDOW = 60  # seconds
_rate_store: dict[str, list[float]] = defaultdict(list)

# Daily LLM API call limit
DAILY_QUERY_LIMIT = 30
_daily_count = 0
_daily_reset_date = datetime.now(timezone.utc).date()

# Query cache: {normalized_query: (answer, timestamp)}
_query_cache: dict[str, tuple[str, float]] = {}
CACHE_TTL = 3600  # 1 hour
CACHE_MAX_SIZE = 100

# Multi-turn chat sessions: {session_id: {"turns": [(role, text)], "ts": last_used}}
_sessions: dict[str, dict] = {}
SESSION_TTL = 1800  # 30 minutes
MAX_SESSIONS = 500
MAX_HISTORY_TURNS = 10  # question+answer pairs kept per session



def check_rate_limit(ip: str) -> None:
    now = time.time()
    _rate_store[ip] = [t for t in _rate_store[ip] if now - t < RATE_WINDOW]
    if len(_rate_store[ip]) >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Too many requests. Please try again later.")
    _rate_store[ip].append(now)


def check_daily_limit() -> None:
    global _daily_count, _daily_reset_date
    today = datetime.now(timezone.utc).date()
    if today != _daily_reset_date:
        _daily_count = 0
        _daily_reset_date = today
    if _daily_count >= DAILY_QUERY_LIMIT:
        raise HTTPException(status_code=429, detail="Daily query limit reached. Please try again tomorrow.")


def get_cached_response(query_text: str) -> str | None:
    key = query_text.strip().lower()
    if key in _query_cache:
        answer, ts = _query_cache[key]
        if time.time() - ts < CACHE_TTL:
            return answer
        del _query_cache[key]
    return None


def set_cache(query_text: str, answer: str) -> None:
    key = query_text.strip().lower()
    if len(_query_cache) >= CACHE_MAX_SIZE:
        oldest_key = min(_query_cache, key=lambda k: _query_cache[k][1])
        del _query_cache[oldest_key]
    _query_cache[key] = (answer, time.time())


# Response Models
class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = None
    session_id: Optional[str] = None  # enables multi-turn follow-up questions


class QueryResponse(BaseModel):
    query: str
    answer: str


def _stored_index_embedding_dim(persist_dir: str) -> int | None:
    """Return the embedding dimension of the persisted index, or None if unknown."""
    try:
        with open(os.path.join(persist_dir, "default__vector_store.json")) as f:
            data = json.load(f)
        embedding_dict = data.get("embedding_dict", {})
        if embedding_dict:
            return len(next(iter(embedding_dict.values())))
    except Exception:
        pass
    return None


def _rebuild_index_from_docs():
    """Rebuild the index from DOCS_DIR with the current embedding model, or None."""
    from llama_index.core import SimpleDirectoryReader, VectorStoreIndex

    if not (os.path.isdir(DOCS_DIR) and os.listdir(DOCS_DIR)):
        print(f"Cannot rebuild index: no documents in {DOCS_DIR}.")
        return None
    try:
        documents = SimpleDirectoryReader(DOCS_DIR).load_data()
        new_index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
        new_index.storage_context.persist(persist_dir=INDEX_PERSIST_DIR)
        print("Index rebuilt from docs and persisted.")
        return new_index
    except Exception as e:
        print(f"Failed to rebuild index from docs: {e}")
        return None


def init_models_and_index():
    """
    Initialize embedding model, llm, and load index from disk (if exists).
    An index built with a different embedding model (e.g. the old Gemini
    3072-dim index) is detected by dimension mismatch and rebuilt from docs.
    Called once at startup.
    """
    global embed_model, llm, index
    if not OPENROUTER_API_KEY:
        print("Skipping model initialization — no API key.")
        return
    global retriever, reranker
    embed_model = FastEmbedEmbedding(
        model_name=EMBED_MODEL_NAME, threads=retrieval.ONNX_THREADS
    )
    reranker = retrieval.load_reranker()

    try:
        llm = OpenRouter(
            model=LLM_MODEL_NAME,
            api_key=OPENROUTER_API_KEY,
            max_tokens=1024,
            # Cap per-request wait so a hung upstream raises instead of blocking
            # the whole stream indefinitely; the stream handler then falls back.
            timeout=20,
        )
    except Exception as e:
        print(f"Failed to initialize LLM: {e}")
        llm = None

    if os.path.isdir(INDEX_PERSIST_DIR) and os.listdir(INDEX_PERSIST_DIR):
        stored_dim = _stored_index_embedding_dim(INDEX_PERSIST_DIR)
        model_dim = len(embed_model.get_text_embedding("dimension probe"))
        if stored_dim is not None and stored_dim != model_dim:
            print(
                f"Persisted index embedding dim ({stored_dim}) does not match "
                f"current model dim ({model_dim}); rebuilding from docs."
            )
            index = _rebuild_index_from_docs()
        else:
            try:
                storage_context = StorageContext.from_defaults(
                    persist_dir=INDEX_PERSIST_DIR
                )
                index = load_index_from_storage(storage_context, embed_model=embed_model)
                print("Index loaded from disk.")
            except Exception as e:
                print(f"Failed to load index from disk: {e}")
                index = _rebuild_index_from_docs()
    else:
        print("No index on disk yet; trying to build from docs.")
        index = _rebuild_index_from_docs()

    if index is not None:
        retriever = retrieval.build_hybrid_retriever(index)


def init_sheets_client():
    """Initialize Google Sheets client from SHEETS_JSON_KEY env var."""
    global sheets_worksheet
    sheets_json = os.getenv("SHEETS_JSON_KEY")
    if not sheets_json:
        print("SHEETS_JSON_KEY not set; skipping Sheets initialization.")
        sheets_worksheet = None
        return
    try:
        creds_info = json.loads(sheets_json)
        scopes = ["https://www.googleapis.com/auth/spreadsheets"]
        creds = Credentials.from_service_account_info(creds_info, scopes=scopes)
        gc = gspread.authorize(creds)
        sheets_worksheet = gc.open_by_key(SHEET_ID).sheet1
        print("Google Sheets client initialized.")
    except Exception as e:
        print(f"Failed to initialize Sheets client: {e}")
        sheets_worksheet = None


def get_country_from_ip(ip: str) -> str:
    try:
        resp = httpx.get(f"http://ip-api.com/json/{ip}?fields=country", timeout=3)
        if resp.status_code == 200:
            return resp.json().get("country", "Unknown")
    except Exception:
        pass
    return "Unknown"


def log_to_sheets(query_text: str, response_text: str, client_ip: str) -> None:
    try:
        if sheets_worksheet is None:
            return
        country = get_country_from_ip(client_ip)
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        sheets_worksheet.append_row(
            [timestamp, query_text, response_text, country],
            value_input_option="USER_ENTERED",
        )
    except Exception as e:
        print(f"Sheets log insert failed: {e}")


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", model_loaded=index is not None)


QA_TEMPLATE = (
    SYSTEM_PROMPT + "\n\nContext:\n{context_str}\n\nQuestion: {query_str}\nAnswer:"
)

CONDENSE_TEMPLATE = (
    "Given the conversation below and a follow-up question, rephrase the "
    "follow-up as a single standalone question about Rahul Krishnan. Return "
    "only the rewritten question, nothing else.\n\n"
    "Conversation:\n{history}\n\nFollow-up question: {question}\n\n"
    "Standalone question:"
)


def _get_session_history(session_id: str | None) -> list[tuple[str, str]]:
    if not session_id:
        return []
    now = time.time()
    for sid in [s for s, data in _sessions.items() if now - data["ts"] > SESSION_TTL]:
        del _sessions[sid]
    session = _sessions.get(session_id)
    return session["turns"] if session else []


def _append_session_turn(session_id: str | None, question: str, answer: str) -> None:
    if not session_id:
        return
    if session_id not in _sessions and len(_sessions) >= MAX_SESSIONS:
        oldest = min(_sessions, key=lambda s: _sessions[s]["ts"])
        del _sessions[oldest]
    session = _sessions.setdefault(session_id, {"turns": [], "ts": 0})
    session["turns"].append((question, answer))
    session["turns"] = session["turns"][-MAX_HISTORY_TURNS:]
    session["ts"] = time.time()


def _condense_question(history: list[tuple[str, str]], question: str) -> str:
    """Rewrite a follow-up question as standalone using the chat history, so
    retrieval and caching work on the full meaning ('what did he do there?'
    -> 'what did Rahul do at SAP?')."""
    history_str = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history)
    try:
        condensed = str(
            llm.complete(CONDENSE_TEMPLATE.format(history=history_str, question=question))
        ).strip()
        return condensed or question
    except Exception as e:
        print(f"Condense step failed ({e}); using original question.")
        return question


def _build_prompt(query_text: str, top_k: int) -> str:
    """Hybrid retrieve (BM25 + vector fusion), rerank locally, build QA prompt."""
    nodes = retrieval.retrieve(retriever, reranker, query_text, top_k)
    context_str = "\n\n".join(n.get_content() for n in nodes)
    return QA_TEMPLATE.format(context_str=context_str, query_str=query_text)


def _complete_with_retry(prompt: str, attempts: int = 2, min_chars: int = 20) -> str:
    """The free router occasionally lands on a model that returns a degenerate
    non-answer (e.g. a bare moderation verdict). Retry once — a re-route
    almost always picks a different model."""
    answer = ""
    for _ in range(attempts):
        answer = str(llm.complete(prompt)).strip()
        if len(answer) >= min_chars:
            return answer
    return answer


def _stream_llm_tokens(prompt: str):
    for chunk in llm.stream_complete(prompt):
        if chunk.delta:
            yield chunk.delta


def _validate_query(request: QueryRequest, req: Request) -> tuple[str, str, int]:
    """Common validation for query endpoints. Returns (query_text, client_ip, top_k)."""
    client_ip = req.headers.get("X-Forwarded-For", req.client.host or "").split(",")[0].strip()
    check_rate_limit(client_ip)
    check_daily_limit()
    query_text = request.query
    if index is None:
        raise HTTPException(status_code=500, detail="Index not built yet. Call /reindex first.")
    if not query_text:
        raise HTTPException(status_code=400, detail="Query text is required.")
    return query_text, client_ip, request.top_k or 5


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest, background_tasks: BackgroundTasks, req: Request):
    global _daily_count
    query_text, client_ip, top_k = _validate_query(request, req)
    history = _get_session_history(request.session_id)
    try:
        standalone = _condense_question(history, query_text) if history else query_text
        cached = get_cached_response(standalone)
        if cached is not None:
            _append_session_turn(request.session_id, query_text, cached)
            return QueryResponse(query=query_text, answer=cached)
        answer = _complete_with_retry(_build_prompt(standalone, top_k))
        _daily_count += 1
        set_cache(standalone, answer)
        _append_session_turn(request.session_id, query_text, answer)
        background_tasks.add_task(log_to_sheets, query_text, answer, client_ip)
        return QueryResponse(query=query_text, answer=answer)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/stream")
def query_stream(request: QueryRequest, background_tasks: BackgroundTasks, req: Request):
    global _daily_count
    query_text, client_ip, top_k = _validate_query(request, req)
    history = _get_session_history(request.session_id)

    try:
        t0 = time.time()
        standalone = _condense_question(history, query_text) if history else query_text
        t_condense = time.time()
        cached = get_cached_response(standalone)
        if cached is not None:
            _append_session_turn(request.session_id, query_text, cached)

            def cached_gen():
                yield f"data: {json.dumps({'token': cached})}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(cached_gen(), media_type="text/event-stream")

        prompt = _build_prompt(standalone, top_k)
        t_retrieval = time.time()
        print(
            f"[timing] condense={t_condense - t0:.2f}s "
            f"retrieval={t_retrieval - t_condense:.2f}s history={bool(history)}"
        )
        _daily_count += 1

        def token_generator():
            full_response = ""
            gen_start = time.time()
            first_token_at = None
            try:
                for token in _stream_llm_tokens(prompt):
                    if first_token_at is None:
                        first_token_at = time.time()
                        print(
                            f"[timing] llm_ttft={first_token_at - gen_start:.2f}s "
                            f"time_to_first_token_overall={first_token_at - t0:.2f}s"
                        )
                    full_response += token
                    yield f"data: {json.dumps({'token': token})}\n\n"
            except Exception as e:
                print(f"Stream interrupted: {e}")

            # The free model intermittently yields an empty stream (hang, rate
            # limit, or moderation refusal), which the client surfaces as
            # "Generation stopped". If nothing streamed, fall back to the
            # non-streaming retry path, which re-routes and returns a real answer.
            if not full_response.strip():
                try:
                    fallback = _complete_with_retry(prompt, attempts=1).strip()
                except Exception as e:
                    print(f"Fallback completion failed: {e}")
                    fallback = ""
                if fallback:
                    full_response = fallback
                    yield f"data: {json.dumps({'token': fallback})}\n\n"
                else:
                    yield f"data: {json.dumps({'error': 'The model is temporarily unavailable. Please try again.'})}\n\n"

            yield "data: [DONE]\n\n"
            if full_response:
                set_cache(standalone, full_response)
                _append_session_turn(request.session_id, query_text, full_response)
                background_tasks.add_task(log_to_sheets, query_text, full_response, client_ip)

        return StreamingResponse(token_generator(), media_type="text/event-stream")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    try:
        uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
    except Exception as e:
        print(f"Error starting server: {e}")
        raise e
