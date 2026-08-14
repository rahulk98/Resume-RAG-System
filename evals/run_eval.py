"""RAG evaluation harness for the Resume RAG System.

Offline mode (default, CI-safe — no API key needed):
    python evals/run_eval.py
  Builds the full hybrid retrieval pipeline (local embeddings + BM25 fusion +
  cross-encoder rerank) over the sample docs and scores retrieval quality
  against the golden Q&A set. Fails (exit 1) below the hit-rate threshold.

Live mode (needs OPENROUTER_API_KEY):
    python evals/run_eval.py --live
  Additionally generates real answers through OpenRouter and scores:
  - keyword coverage: expected facts present in the answer
  - abstention: questions outside the docs get an honest "don't know"
  - faithfulness: an LLM judge checks the answer is grounded in the context
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RETRIEVAL_THRESHOLD = 0.9
ANSWER_THRESHOLD = 0.8
TOP_K = 5

EVALS_DIR = os.path.dirname(os.path.abspath(__file__))
GOLDEN_PATH = os.path.join(EVALS_DIR, "golden_qa.jsonl")
DEFAULT_DOCS = os.path.join(EVALS_DIR, "sample_docs")

QA_TEMPLATE = (
    "You are a helpful assistant that answers questions about Rahul Krishnan based on his resume, "
    "CV, and project documents. Be concise, professional, and friendly. "
    "If the provided context doesn't contain enough information to answer, say so honestly. "
    "Do not make up information that isn't in the documents."
    "\n\nContext:\n{context_str}\n\nQuestion: {query_str}\nAnswer:"
)

JUDGE_TEMPLATE = (
    "You are a strict evaluator. Given a context and an answer, decide whether "
    "every factual claim in the answer is supported by the context. Reply with "
    "exactly one word: YES if fully supported, NO otherwise.\n\n"
    "Context:\n{context}\n\nAnswer:\n{answer}\n\nFully supported (YES/NO):"
)

ABSTAIN_MARKERS = [
    "don't", "do not", "doesn't", "does not", "no information", "not mentioned",
    "not included", "not provided", "not specified", "sorry", "unable",
    "cannot", "can't", "not contain",
]


def load_golden(path: str = GOLDEN_PATH) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_pipeline(docs_dir: str):
    from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
    from llama_index.embeddings.fastembed import FastEmbedEmbedding

    import retrieval

    documents = SimpleDirectoryReader(docs_dir).load_data()
    embed_model = FastEmbedEmbedding(
        model_name=os.getenv("EMBED_MODEL_NAME", "BAAI/bge-small-en-v1.5")
    )
    index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
    retriever = retrieval.build_hybrid_retriever(index)
    reranker = retrieval.load_reranker()
    return retriever, reranker


def get_context(retriever, reranker, question: str, top_k: int = TOP_K) -> str:
    import retrieval

    nodes = retrieval.retrieve(retriever, reranker, question, top_k)
    return "\n\n".join(n.get_content() for n in nodes)


def eval_retrieval(retriever, reranker, golden: list[dict]) -> tuple[float, list[dict]]:
    """Fraction of questions whose expected keywords all appear in the
    retrieved context. Deterministic and fully offline."""
    rows = []
    scored = [g for g in golden if g["retrieval_keywords"]]
    for item in scored:
        context = get_context(retriever, reranker, item["question"])
        hit = all(kw.lower() in context.lower() for kw in item["retrieval_keywords"])
        rows.append({"id": item["id"], "retrieval_hit": hit})
    hit_rate = sum(r["retrieval_hit"] for r in rows) / len(rows) if rows else 1.0
    return hit_rate, rows


def eval_answers_live(retriever, reranker, golden: list[dict]) -> tuple[float, list[dict]]:
    """Generate real answers via OpenRouter and score keyword coverage,
    abstention behavior, and LLM-judged faithfulness."""
    from llama_index.llms.openrouter import OpenRouter

    llm = OpenRouter(
        model=os.getenv("OPENROUTER_MODEL", "openrouter/free"),
        api_key=os.environ["OPENROUTER_API_KEY"],
        max_tokens=1024,
    )
    def complete_with_retry(prompt: str, attempts: int = 2, min_chars: int = 20) -> str:
        # the free router occasionally returns a degenerate non-answer; re-route
        answer = ""
        for _ in range(attempts):
            answer = str(llm.complete(prompt)).strip()
            if len(answer) >= min_chars:
                return answer
        return answer

    rows = []
    for item in golden:
        context = get_context(retriever, reranker, item["question"])
        answer = complete_with_retry(
            QA_TEMPLATE.format(context_str=context, query_str=item["question"])
        )
        row = {"id": item["id"], "answer": answer}
        if item["should_abstain"]:
            row["pass"] = any(m in answer.lower() for m in ABSTAIN_MARKERS)
            row["check"] = "abstained" if row["pass"] else "DID NOT ABSTAIN"
        else:
            coverage = all(
                any(kw.lower() in answer.lower() for kw in group)
                for group in item["expected_keywords"]
            )
            verdict = ""
            for _ in range(2):  # judge is also served by the free router
                verdict = str(
                    llm.complete(JUDGE_TEMPLATE.format(context=context, answer=answer))
                ).strip().upper()
                if verdict.startswith(("YES", "NO")):
                    break
            faithful = verdict.startswith("YES")
            row["pass"] = coverage and faithful
            row["check"] = f"coverage={coverage} faithful={faithful}"
        rows.append(row)
    score = sum(r["pass"] for r in rows) / len(rows) if rows else 1.0
    return score, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", default=DEFAULT_DOCS, help="docs dir to index")
    parser.add_argument("--live", action="store_true", help="also eval real answers via OpenRouter")
    args = parser.parse_args()

    golden = load_golden()
    print(f"Golden set: {len(golden)} questions | docs: {args.docs}")
    retriever, reranker = build_pipeline(args.docs)

    hit_rate, rows = eval_retrieval(retriever, reranker, golden)
    print("\n== Retrieval eval (offline) ==")
    for r in rows:
        print(f"  {'PASS' if r['retrieval_hit'] else 'FAIL'}  {r['id']}")
    print(f"Hit rate: {hit_rate:.0%} (threshold {RETRIEVAL_THRESHOLD:.0%})")
    failed = hit_rate < RETRIEVAL_THRESHOLD

    if args.live:
        if not os.getenv("OPENROUTER_API_KEY"):
            print("OPENROUTER_API_KEY not set; cannot run --live eval.")
            return 2
        score, rows = eval_answers_live(retriever, reranker, golden)
        print("\n== Answer eval (live, via OpenRouter) ==")
        for r in rows:
            print(f"  {'PASS' if r['pass'] else 'FAIL'}  {r['id']}: {r['check']}")
        print(f"Answer score: {score:.0%} (threshold {ANSWER_THRESHOLD:.0%})")
        failed = failed or score < ANSWER_THRESHOLD

    print("\nRESULT:", "FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
