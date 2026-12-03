"""Score search alone, without the LLM: does the evidence show up, and how high?

    python -m evals.run_retrieval                         keyword, vector, hybrid on dev
    python -m evals.run_retrieval --variants bge_plain bge_prefixed minilm_prefixed
    python -m evals.run_retrieval --split test            final numbers only, after tuning

For every question with relevant documents (from golden.jsonl), each search returns its top
10, scored with:
    recall@5    share of the relevant documents in the top 5: what the LLM gets to see
    recall@10   the same for the top 10: is the evidence close, just ranked too low?
    MRR         average of 1 / position of the first relevant result

Search gets the same filters as in the app: the scope check reads make, model and year
from the question, and an out-of-scope question finds nothing (the app would refuse it).
Results: printed as a table and saved to evals/results/retrieval-<split>.json.
"""

import argparse
import json
import statistics
import sys
import time
from collections.abc import Callable
from typing import Any

import psycopg

from evals.check_golden import GOLDEN, load
from evals.metrics import recall_at_k, reciprocal_rank
from evals.run_full import RESULTS
from vsrag.db import get_conn
from vsrag.embed import VARIANTS, embed_query
from vsrag.pipeline import DEFAULT_CONFIG
from vsrag.scope import check_scope, known_models
from vsrag.search import SearchFilters, hybrid_search, keyword_search, vector_search

MODES = ("keyword", "vector", "hybrid")
TOP = 10  # results scored per question
LLM_SEES = DEFAULT_CONFIG.k  # 5: the documents the answer step gets

# A golden-set row -> document ids, best first
Search = Callable[[dict[str, Any]], list[str]]


def retrieval_questions(rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    """Questions in `split` that have documents to find (unanswerable ones have none)."""
    return [r for r in rows if r["split"] == split and r["relevant_document_ids"]]


def evaluate(questions: list[dict[str, Any]], search: Search) -> dict[str, Any]:
    """Run `search` on every question; average the scores over questions."""
    per_question = []
    if questions:
        search(questions[0])  # untimed: the first query of a setup pays for cold caches
    for question in questions:
        start = time.perf_counter()
        ranked = search(question)[:TOP]
        ms = (time.perf_counter() - start) * 1000
        relevant = question["relevant_document_ids"]
        per_question.append(
            {
                "id": question["id"],
                f"recall@{LLM_SEES}": recall_at_k(ranked, relevant, LLM_SEES),
                f"recall@{TOP}": recall_at_k(ranked, relevant, TOP),
                "rr": reciprocal_rank(ranked, relevant),
                "ms": round(ms, 1),
                "ranked": ranked,
                "relevant": relevant,
            }
        )
    return {
        "questions": len(per_question),
        f"recall@{LLM_SEES}": _mean(per_question, f"recall@{LLM_SEES}"),
        f"recall@{TOP}": _mean(per_question, f"recall@{TOP}"),
        "mrr": _mean(per_question, "rr"),
        "median_ms": statistics.median(q["ms"] for q in per_question) if per_question else None,
        "per_question": per_question,
    }


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    return statistics.fmean(r[key] for r in rows) if rows else None


def make_search(conn: psycopg.Connection, mode: str, variant: str) -> Search:
    """A search function for one setup, filtering the way the app does."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    if mode != "keyword":
        embedded = conn.execute(
            "SELECT EXISTS (SELECT 1 FROM embeddings WHERE variant = %s)", (variant,)
        ).fetchone()
        if not (embedded and embedded[0]):
            raise ValueError(
                f"no {variant} embeddings yet: run python -m vsrag.embed {variant} first"
            )
        embed_query("warm up", variant)  # load the model now, so it isn't timed
    models = known_models(conn)

    def search(question: dict[str, Any]) -> list[str]:
        scope = check_scope(question["question"], SearchFilters(**question["filters"]), models)
        if not scope.in_scope:
            return []
        text, filters = question["question"], scope.filters
        if mode == "keyword":
            hits = keyword_search(conn, text, filters, TOP)
        elif mode == "vector":
            hits = vector_search(conn, embed_query(text, variant), variant, filters, TOP)
        else:
            return [h.document_id for h in hybrid_search(conn, text, variant, filters, TOP)]
        return [h.document_id for h in hits]

    return search


def main() -> int:  # pragma: no cover
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument(
        "--variants", nargs="+", choices=sorted(VARIANTS), default=[DEFAULT_CONFIG.variant]
    )
    args = parser.parse_args()

    rows, errors = load(GOLDEN)
    if errors:
        print("\n".join(errors))
        return 1
    questions = retrieval_questions(rows, args.split)

    setups = []
    for mode in args.modes:
        # Keyword search doesn't use embeddings: one run covers every variant.
        for variant in ["-"] if mode == "keyword" else args.variants:
            setups.append((mode, variant))

    results = []
    with get_conn() as conn:
        for mode, variant in setups:
            summary = evaluate(questions, make_search(conn, mode, variant))
            results.append({"mode": mode, "variant": variant} | summary)

    print(f"{len(questions)} {args.split} questions with relevant documents\n")
    print(f"{'mode':8} {'variant':16} recall@{LLM_SEES}  recall@{TOP}  MRR    median ms")
    for r in results:
        print(
            f"{r['mode']:8} {r['variant']:16} {r[f'recall@{LLM_SEES}']:8.3f}  "
            f"{r[f'recall@{TOP}']:9.3f}  {r['mrr']:.3f}  {r['median_ms']:9.1f}"
        )
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"retrieval-{args.split}.json"
    path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\nPer-question details: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
