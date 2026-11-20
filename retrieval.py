"""Hybrid retrieval pipeline: BM25 + vector fusion, reranked by a local
ONNX cross-encoder. Everything runs in-process — no API calls, no cost.

Used by both the API (app.py) and the eval harness (evals/run_eval.py).
"""

import os

from llama_index.core.llms import MockLLM
from llama_index.core.retrievers import QueryFusionRetriever

RERANK_MODEL_NAME = os.getenv("RERANK_MODEL_NAME", "Xenova/ms-marco-MiniLM-L-6-v2")
# ONNX intra-op threads. On Cloud Run (cpu=1) onnxruntime otherwise spawns one
# thread per HOST core and thrashes on the single allocated vCPU, turning a
# sub-second rerank into ~8s. Pin it to the CPU allocation (override per --cpu).
ONNX_THREADS = int(os.getenv("ONNX_THREADS", "1"))
# Candidates fetched per retriever before fusion + reranking narrows them down.
# Kept generous: the corpus is small (~50 nodes) and some key docs (e.g. the MSc
# thesis) are a single chunk, so a small pool dropped them before the reranker
# ever saw them. The cross-encoder rerank does the real precision work.
CANDIDATE_POOL = 20
# Only the top fused candidates go through the cross-encoder. Each pair fills
# the model's 512-token input, so on the 2-vCPU personal-box reranking 20 took
# ~4s and 10 takes ~2s, with the same top-5 on 28 of 30 sampled slots.
RERANK_POOL = int(os.getenv("RERANK_POOL", "10"))


def build_hybrid_retriever(index, candidate_pool: int = CANDIDATE_POOL):
    """Fuse vector search (semantic) with BM25 (keyword) via reciprocal rank
    fusion. Falls back to vector-only if the BM25 index can't be built."""
    vector_retriever = index.as_retriever(similarity_top_k=candidate_pool)
    try:
        from llama_index.retrievers.bm25 import BM25Retriever

        bm25_retriever = BM25Retriever.from_defaults(
            docstore=index.docstore, similarity_top_k=candidate_pool
        )
    except Exception as e:
        print(f"BM25 unavailable ({e}); falling back to vector-only retrieval.")
        return vector_retriever
    return QueryFusionRetriever(
        [vector_retriever, bm25_retriever],
        mode="reciprocal_rerank",
        similarity_top_k=candidate_pool,
        num_queries=1,  # no LLM query expansion — keep retrieval free and fast
        use_async=False,
        llm=MockLLM(),  # required by the constructor, never called with num_queries=1
    )


def load_reranker():
    """Local cross-encoder reranker (ONNX via fastembed), or None if unavailable."""
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(model_name=RERANK_MODEL_NAME, threads=ONNX_THREADS)
    except Exception as e:
        print(f"Reranker unavailable ({e}); skipping rerank stage.")
        return None


def rerank_nodes(reranker, query_text: str, nodes: list, top_k: int) -> list:
    """Order retrieved nodes by cross-encoder relevance and keep the top_k."""
    if reranker is None or not nodes:
        return nodes[:top_k]
    nodes = nodes[:RERANK_POOL]
    scores = list(reranker.rerank(query_text, [n.get_content() for n in nodes]))
    ranked = sorted(zip(nodes, scores), key=lambda pair: pair[1], reverse=True)
    return [node for node, _ in ranked[:top_k]]


def retrieve(retriever, reranker, query_text: str, top_k: int) -> list:
    """Full pipeline: hybrid retrieve a candidate pool, then rerank to top_k."""
    nodes = retriever.retrieve(query_text)
    return rerank_nodes(reranker, query_text, nodes, top_k)
