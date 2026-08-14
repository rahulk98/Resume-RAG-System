"""Retrieval-quality gate: the hybrid pipeline must surface the expected
facts for the golden questions. Offline — no API key needed."""

from evals import run_eval


def test_retrieval_hit_rate_meets_threshold():
    golden = run_eval.load_golden()
    retriever, reranker = run_eval.build_pipeline(run_eval.DEFAULT_DOCS)
    hit_rate, rows = run_eval.eval_retrieval(retriever, reranker, golden)
    misses = [r["id"] for r in rows if not r["retrieval_hit"]]
    assert hit_rate >= run_eval.RETRIEVAL_THRESHOLD, f"retrieval misses: {misses}"
