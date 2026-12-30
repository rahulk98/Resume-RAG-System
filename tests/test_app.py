"""Tests for the RAG Resume API after the Gemini -> OpenRouter migration.

The LLM is mocked (MockLLM) so no API key or network is needed, while the
embedding path is exercised for real with the local fastembed model.

Run the live OpenRouter smoke tests with:  pytest -m live  (needs OPENROUTER_API_KEY)
"""

import json
import os

import pytest
from fastapi.testclient import TestClient
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.llms import MockLLM
from llama_index.embeddings.fastembed import FastEmbedEmbedding

import app as app_module
import retrieval

SAMPLE_DOCS = [
    Document(text="Rahul Krishnan is a software engineer with experience in Python, "
                  "FastAPI, and machine learning. He built a RAG-based resume assistant."),
    Document(text="Rahul's skills include Python, SQL, Docker, GCP, LlamaIndex, "
                  "and building REST APIs with FastAPI."),
    Document(text="Rahul studied computer science and has worked on data engineering "
                  "and LLM-powered applications."),
]


class CountingMockLLM(MockLLM):
    """MockLLM that counts completion calls, to verify caching behavior."""

    call_count: int = 0

    def complete(self, *args, **kwargs):
        CountingMockLLM.call_count += 1
        return super().complete(*args, **kwargs)

    def stream_complete(self, *args, **kwargs):
        CountingMockLLM.call_count += 1
        return super().stream_complete(*args, **kwargs)


@pytest.fixture(scope="session")
def embed_model():
    return FastEmbedEmbedding(model_name="BAAI/bge-small-en-v1.5")


@pytest.fixture(scope="session")
def vector_index(embed_model):
    return VectorStoreIndex.from_documents(SAMPLE_DOCS, embed_model=embed_model)


@pytest.fixture(scope="session")
def hybrid_retriever(vector_index):
    return retrieval.build_hybrid_retriever(vector_index)


@pytest.fixture()
def client(vector_index, embed_model, hybrid_retriever):
    """TestClient with a real (local-embedding) hybrid index and a mocked LLM."""
    app_module.index = vector_index
    app_module.embed_model = embed_model
    app_module.retriever = hybrid_retriever
    app_module.reranker = None  # cross-encoder covered by test_retrieval tests
    app_module.llm = CountingMockLLM(max_tokens=32)
    CountingMockLLM.call_count = 0
    # reset per-test state
    app_module._rate_store.clear()
    app_module._query_cache.clear()
    app_module._sessions.clear()
    app_module._daily_count = 0
    yield TestClient(app_module.app)
    app_module.index = None
    app_module.retriever = None
    app_module.llm = None


def test_health_with_index(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_health_without_index(client):
    app_module.index = None
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is False


def test_query_happy_path(client):
    r = client.post("/query", json={"query": "What are Rahul's skills?"})
    assert r.status_code == 200
    body = r.json()
    assert body["query"] == "What are Rahul's skills?"
    assert isinstance(body["answer"], str) and len(body["answer"]) > 0


def test_query_empty_string_rejected(client):
    r = client.post("/query", json={"query": ""})
    assert r.status_code == 400


def test_query_missing_field_rejected(client):
    r = client.post("/query", json={})
    assert r.status_code == 422


def test_query_without_index_returns_500(client):
    app_module.index = None
    r = client.post("/query", json={"query": "anything"})
    assert r.status_code == 500
    assert "Index not built" in r.json()["detail"]


def test_rate_limit_kicks_in_at_11th_request(client):
    for i in range(app_module.RATE_LIMIT):
        r = client.post("/query", json={"query": f"question number {i}"})
        assert r.status_code == 200, f"request {i} unexpectedly failed: {r.text}"
    r = client.post("/query", json={"query": "one too many"})
    assert r.status_code == 429
    assert "Too many requests" in r.json()["detail"]


def test_rate_limit_is_per_ip(client):
    for i in range(app_module.RATE_LIMIT):
        client.post("/query", json={"query": f"q{i}"})
    r = client.post(
        "/query",
        json={"query": "from another ip"},
        headers={"X-Forwarded-For": "203.0.113.7"},
    )
    assert r.status_code == 200


def test_daily_limit_blocks_requests(client):
    app_module._daily_count = app_module.DAILY_QUERY_LIMIT
    r = client.post("/query", json={"query": "over the daily limit"})
    assert r.status_code == 429
    assert "Daily query limit" in r.json()["detail"]


def test_daily_limit_resets_on_new_day(client):
    from datetime import date
    app_module._daily_count = app_module.DAILY_QUERY_LIMIT
    app_module._daily_reset_date = date(2000, 1, 1)
    r = client.post("/query", json={"query": "new day query"})
    assert r.status_code == 200
    assert app_module._daily_count == 1


def test_cache_serves_repeat_query_without_llm_call(client):
    q = {"query": "Tell me about Rahul"}
    r1 = client.post("/query", json=q)
    assert r1.status_code == 200
    assert CountingMockLLM.call_count == 1
    count_after_first = app_module._daily_count

    r2 = client.post("/query", json=q)
    assert r2.status_code == 200
    assert r2.json()["answer"] == r1.json()["answer"]
    assert CountingMockLLM.call_count == 1  # served from cache
    assert app_module._daily_count == count_after_first  # no quota consumed


def test_cache_is_case_insensitive(client):
    client.post("/query", json={"query": "Who is Rahul?"})
    client.post("/query", json={"query": "  who is rahul?  "})
    assert CountingMockLLM.call_count == 1


def test_stream_endpoint_sse_format(client):
    r = client.post("/query/stream", json={"query": "What did Rahul build?"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    body = r.text
    # real token-by-token streaming: several token events, not one buffered blob
    assert body.count("data: ") > 3
    assert body.rstrip().endswith("data: [DONE]")
    tokens = [
        json.loads(line[6:])["token"]
        for line in body.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert len("".join(tokens)) > 0


def test_stream_endpoint_caches_response(client):
    client.post("/query/stream", json={"query": "streaming cache test"})
    assert CountingMockLLM.call_count == 1
    r2 = client.post("/query/stream", json={"query": "streaming cache test"})
    assert r2.status_code == 200
    assert CountingMockLLM.call_count == 1  # second call served from cache
    assert "data: [DONE]" in r2.text


def test_index_persist_and_reload_roundtrip(tmp_path, embed_model, vector_index):
    """The persisted index reloads with the same local embedding model (what
    app startup does) and still retrieves relevant nodes."""
    from llama_index.core import StorageContext, load_index_from_storage

    persist_dir = str(tmp_path / "index")
    vector_index.storage_context.persist(persist_dir=persist_dir)

    storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
    reloaded = load_index_from_storage(storage_context, embed_model=embed_model)
    nodes = reloaded.as_retriever(similarity_top_k=2).retrieve("What are Rahul's skills?")
    assert len(nodes) == 2
    assert any("skills" in n.text.lower() or "python" in n.text.lower() for n in nodes)


def test_multi_turn_session_condenses_followup(client):
    r1 = client.post("/query", json={"query": "Where does Rahul work?", "session_id": "s1"})
    assert r1.status_code == 200
    assert CountingMockLLM.call_count == 1  # no history yet -> no condense call

    r2 = client.post("/query", json={"query": "What did he do there?", "session_id": "s1"})
    assert r2.status_code == 200
    # follow-up: one condense call + one answer call
    assert CountingMockLLM.call_count == 3
    assert len(app_module._sessions["s1"]["turns"]) == 2


def test_sessions_are_isolated(client):
    client.post("/query", json={"query": "Question one", "session_id": "a"})
    client.post("/query", json={"query": "Question two", "session_id": "b"})
    assert len(app_module._sessions["a"]["turns"]) == 1
    assert len(app_module._sessions["b"]["turns"]) == 1


def test_session_without_id_is_stateless(client):
    client.post("/query", json={"query": "No session here"})
    assert app_module._sessions == {}


def test_session_history_capped(client):
    for i in range(app_module.MAX_HISTORY_TURNS + 5):
        client.post("/query", json={"query": f"unique question {i}", "session_id": "cap"})
    assert len(app_module._sessions["cap"]["turns"]) == app_module.MAX_HISTORY_TURNS


def test_expired_session_forgotten(client):
    client.post("/query", json={"query": "Old question", "session_id": "expiring"})
    app_module._sessions["expiring"]["ts"] -= app_module.SESSION_TTL + 1
    app_module.purge_expired()
    assert app_module._get_session_history("expiring") == []


def test_expired_ip_and_answer_are_dropped(client):
    client.post("/query", json={"query": "Old question"}, headers={"X-Forwarded-For": "203.0.113.7"})
    app_module._rate_store["203.0.113.7"][-1] -= app_module.RATE_WINDOW + 1
    answer, ts = app_module._query_cache["old question"]
    app_module._query_cache["old question"] = (answer, ts - app_module.CACHE_TTL - 1)
    client.post("/query", json={"query": "New question"})
    assert "203.0.113.7" not in app_module._rate_store
    assert "old question" not in app_module._query_cache


def test_hybrid_retrieval_finds_keyword_and_semantic_matches(hybrid_retriever):
    """BM25 catches exact keywords; vector side catches paraphrases."""
    keyword_nodes = retrieval.retrieve(hybrid_retriever, None, "LlamaIndex", 2)
    assert any("LlamaIndex" in n.get_content() for n in keyword_nodes)
    semantic_nodes = retrieval.retrieve(
        hybrid_retriever, None, "What web backend technologies does he know?", 2
    )
    assert any("FastAPI" in n.get_content() for n in semantic_nodes)


def test_reranker_orders_by_relevance(hybrid_retriever):
    """The local cross-encoder puts the most relevant chunk first."""
    reranker = retrieval.load_reranker()
    assert reranker is not None
    nodes = retrieval.retrieve(hybrid_retriever, reranker, "What are Rahul's skills?", 3)
    assert len(nodes) == 3
    assert "skills" in nodes[0].get_content().lower()


@pytest.fixture()
def old_gemini_style_index_dir(tmp_path):
    """Persist an index built with 3072-dim embeddings, like the old Gemini index."""
    from llama_index.core.embeddings import MockEmbedding

    persist_dir = str(tmp_path / "old_index")
    old_index = VectorStoreIndex.from_documents(
        SAMPLE_DOCS, embed_model=MockEmbedding(embed_dim=3072)
    )
    old_index.storage_context.persist(persist_dir=persist_dir)
    return persist_dir


def _run_startup(monkeypatch, persist_dir, docs_dir):
    monkeypatch.setattr(app_module, "OPENROUTER_API_KEY", "dummy-key")
    monkeypatch.setattr(app_module, "INDEX_PERSIST_DIR", persist_dir)
    monkeypatch.setattr(app_module, "DOCS_DIR", docs_dir)
    app_module.index = None
    app_module.init_models_and_index()


def test_startup_detects_stored_dim(old_gemini_style_index_dir):
    assert app_module._stored_index_embedding_dim(old_gemini_style_index_dir) == 3072


def test_startup_rebuilds_old_gemini_index_from_docs(
    monkeypatch, tmp_path, old_gemini_style_index_dir
):
    """Backwards compatibility: a Docker rebuild that ships the old Gemini-built
    index must not break — the app rebuilds it from docs/ at startup."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "resume.txt").write_text(
        "Rahul Krishnan is a software engineer skilled in Python and FastAPI."
    )

    _run_startup(monkeypatch, old_gemini_style_index_dir, str(docs_dir))

    assert app_module.index is not None
    # rebuilt index was re-persisted with the new model's dimension
    assert app_module._stored_index_embedding_dim(old_gemini_style_index_dir) == 384
    nodes = app_module.index.as_retriever(similarity_top_k=1).retrieve("Rahul's skills?")
    assert len(nodes) == 1
    app_module.index = None
    app_module.llm = None


def test_startup_old_index_without_docs_degrades_gracefully(
    monkeypatch, tmp_path, old_gemini_style_index_dir
):
    """No docs to rebuild from: the app must still boot with index unset."""
    _run_startup(monkeypatch, old_gemini_style_index_dir, str(tmp_path / "missing_docs"))

    assert app_module.index is None
    client = TestClient(app_module.app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is False
    app_module.llm = None


def test_startup_loads_matching_index_without_rebuild(monkeypatch, tmp_path, vector_index):
    """A current-format (384-dim) index loads directly, no rebuild attempted."""
    persist_dir = str(tmp_path / "current_index")
    vector_index.storage_context.persist(persist_dir=persist_dir)

    _run_startup(monkeypatch, persist_dir, str(tmp_path / "missing_docs"))

    assert app_module.index is not None
    app_module.index = None
    app_module.llm = None


def test_openrouter_llm_configuration():
    """The OpenRouter LLM wires up with the free-router default and streaming support."""
    from llama_index.llms.openrouter import OpenRouter

    llm = OpenRouter(model="openrouter/free", api_key="dummy-key", max_tokens=1024)
    assert llm.model == "openrouter/free"
    assert llm.metadata.is_chat_model


@pytest.mark.live
@pytest.mark.skipif(
    not os.getenv("OPENROUTER_API_KEY"),
    reason="OPENROUTER_API_KEY not set; skipping live OpenRouter smoke test",
)
def test_openrouter_live_completion():
    from llama_index.llms.openrouter import OpenRouter

    llm = OpenRouter(
        model=os.getenv("OPENROUTER_MODEL", "openrouter/free"),
        api_key=os.getenv("OPENROUTER_API_KEY"),
        max_tokens=64,
    )
    resp = llm.complete("Reply with the single word: pong")
    assert len(str(resp).strip()) > 0


@pytest.mark.live
@pytest.mark.skipif(
    not os.getenv("OPENROUTER_API_KEY"),
    reason="OPENROUTER_API_KEY not set; skipping live OpenRouter streaming test",
)
def test_openrouter_live_streaming():
    from llama_index.llms.openrouter import OpenRouter

    llm = OpenRouter(
        model=os.getenv("OPENROUTER_MODEL", "openrouter/free"),
        api_key=os.getenv("OPENROUTER_API_KEY"),
        max_tokens=64,
    )
    chunks = [c.delta for c in llm.stream_complete("Count from 1 to 5.")]
    assert len(chunks) >= 1
    assert len("".join(filter(None, chunks)).strip()) > 0
