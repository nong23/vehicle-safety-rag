"""Run test questions through the whole pipeline and save what happened, one line each.

    python -m evals.run_full NAME                 all dev questions -> evals/results/NAME.jsonl
    python -m evals.run_full NAME --limit 5       only the first 5 (to measure time per question)
    python -m evals.run_full NAME --split test    the final run: use only after tuning on dev

Method B ("record once, gate later"): the run uses OPEN_GATES, so nothing is stopped by a
threshold. Every record keeps the raw signals the gates look at (the search hits with their
similarities, the draft claims, the judge's verdicts). apply_gates() then decides, for any
thresholds, what the pipeline would have done: tuning thresholds needs no new LLM calls.
This works because the gates only decide whether to stop; they never change what the
steps before them produced.

Saved after every question. If a run stops (Ollama down, Ctrl+C), run the same command
again: questions already in the file are skipped.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import psycopg

from evals.check_golden import GOLDEN, load
from evals.metrics import (
    AbstentionMetrics,
    SelectiveAccuracy,
    abstention_metrics,
    selective_accuracy,
)
from vsrag.answer import Claim
from vsrag.config import settings
from vsrag.db import get_conn
from vsrag.gates import claim_gate, retrieval_gate
from vsrag.llm import LLM, LLMUnavailableError, OllamaLLM
from vsrag.pipeline import DEFAULT_CONFIG, AskResult, PipelineConfig, ask
from vsrag.scope import known_models
from vsrag.search import SearchFilters, SearchHit

RESULTS = Path(__file__).parent / "results"

# Gate 1 passes any similarity; Gate 2 passes as soon as one claim is supported. The gates
# still stop when there is nothing to go on (no similarity at all, no supported claim), and
# they stop at every threshold in those cases, so nothing is lost.
OPEN_GATES = PipelineConfig(min_similarity=-math.inf, min_supported_ratio=0.0)


def current_setup(config: PipelineConfig = OPEN_GATES) -> dict[str, Any]:
    """What produced a run's answers. One results file holds one setup."""
    return {
        "variant": config.variant,
        "k": config.k,
        "answer_model": settings.answer_model,
        "judge_model": settings.judge_model,
    }


def to_record(row: dict[str, Any], result: AskResult) -> dict[str, Any]:
    """One question's result as plain JSON: the golden labels plus the raw signals."""
    trace = result.trace
    return {
        "id": row["id"],
        "split": row["split"],
        "category": row["category"],
        "should_abstain": row["should_abstain"],
        # What the open-gates run did. Only "out_of_scope" is final; the rest is re-decided
        # by apply_gates() for each pair of thresholds.
        "open_status": result.status,
        "open_abstain_reason": result.abstain_reason,
        "hits": [
            {"document_id": h.document_id, "rank": h.rank, "similarity": h.similarity}
            for h in trace.hits
        ],
        "draft_claims": [
            {"text": c.text, "document_ids": list(c.document_ids)} for c in trace.draft_claims
        ],
        "verdicts": trace.verdicts,
        "seconds": trace.seconds,
    }


def apply_gates(
    record: dict[str, Any], min_similarity: float, min_supported_ratio: float
) -> tuple[str, str | None]:
    """(status, abstain_reason) the pipeline would give with these thresholds.

    Same order as pipeline.ask(), and the same gate functions, so the two can't disagree.
    """
    if record["open_abstain_reason"] == "out_of_scope":
        return "abstained", "out_of_scope"  # the scope check doesn't depend on thresholds
    hits = [SearchHit(**hit) for hit in record["hits"]]
    if not retrieval_gate(hits, min_similarity).passed:
        return "abstained", "weak_retrieval"
    claims = tuple(Claim(c["text"], tuple(c["document_ids"])) for c in record["draft_claims"])
    if not claims:
        return "abstained", "no_evidence"
    if not claim_gate(claims, record["verdicts"], min_supported_ratio).passed:
        return "abstained", "unsupported_claims"
    return "answered", None


def score(
    records: list[dict[str, Any]], min_similarity: float, min_supported_ratio: float
) -> AbstentionMetrics:
    """Abstention metrics for a saved run, as if it had used these thresholds."""
    outcomes = [
        {
            "should_abstain": r["should_abstain"],
            "status": apply_gates(r, min_similarity, min_supported_ratio)[0],
        }
        for r in records
    ]
    return abstention_metrics(outcomes)


def selective_score(
    records: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    min_similarity: float,
    min_supported_ratio: float,
) -> SelectiveAccuracy:
    """Refusal rate and accuracy of shown answers at these thresholds, using your answer
    labels (from evals/label.py). The shown answer doesn't change with the thresholds, so
    one label per question serves every threshold pair."""
    correct = {lab["id"]: lab["correct"] for lab in labels if lab["kind"] == "answer"}
    outcomes = [
        {
            "should_abstain": r["should_abstain"],
            "status": apply_gates(r, min_similarity, min_supported_ratio)[0],
            "correct": correct.get(r["id"]),
        }
        for r in records
    ]
    return selective_accuracy(outcomes)


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run(
    conn: psycopg.Connection,
    questions: list[dict[str, Any]],
    llm: LLM,
    path: Path,
    setup: dict[str, Any] | None = None,
) -> None:
    """Answer each question not already in `path`, appending one record per question."""
    setup = setup if setup is not None else current_setup()
    done = load_records(path)
    if any(r["setup"] != setup for r in done):
        raise ValueError(f"{path} holds results from a different setup; use another name")
    # Thresholds are tuned on a whole file, so test questions in a dev file would leak into it.
    splits = {r["split"] for r in done} | {q["split"] for q in questions}
    if len(splits) > 1:
        raise ValueError(f"{path} would mix splits {sorted(splits)}; use another name")
    done_ids = {r["id"] for r in done}
    models = known_models(conn)  # once, instead of once per question

    path.parent.mkdir(parents=True, exist_ok=True)
    for row in questions:
        if row["id"] in done_ids:
            continue
        filters = SearchFilters(**row["filters"])
        result = ask(conn, row["question"], filters, llm, OPEN_GATES, models)
        record = to_record(row, result) | {"setup": setup}
        # Append and close after every question: a crash loses at most the current one.
        with path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        seconds = sum(result.trace.seconds.values())
        print(f"{row['id']:4} {result.status:9} {result.abstain_reason or '':18} {seconds:6.1f} s")


def summary(records: list[dict[str, Any]]) -> str:
    """Time per question, and abstention scores at the current default thresholds."""
    if not records:
        return "0 questions"
    seconds = [sum(r["seconds"].values()) for r in records]
    metrics = score(records, DEFAULT_CONFIG.min_similarity, DEFAULT_CONFIG.min_supported_ratio)
    return "\n".join(
        [
            f"{len(records)} questions",
            f"seconds per question: median {statistics.median(seconds):.1f}, "
            f"max {max(seconds):.1f} (gates open, so every in-scope question used the LLM)",
            f"at min_similarity {DEFAULT_CONFIG.min_similarity}, "
            f"min_supported_ratio {DEFAULT_CONFIG.min_supported_ratio}: {metrics}",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="results go to evals/results/NAME.jsonl")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, help="only the first N questions of the split")
    parser.add_argument("--ids", nargs="+", help="only these questions of the split")
    args = parser.parse_args()

    rows, errors = load(GOLDEN)
    if errors:
        print("\n".join(errors))
        return 1
    questions = [r for r in rows if r["split"] == args.split][: args.limit]
    if args.ids:
        questions = [q for q in questions if q["id"] in args.ids]
    path = RESULTS / f"{args.name}.jsonl"

    try:
        with get_conn() as conn:
            run(conn, questions, OllamaLLM(), path)
    except LLMUnavailableError as error:
        print(f"\nStopped: {error}\nProgress is saved. Start Ollama and run the same command.")
        return 1
    records = [r for r in load_records(path) if r["id"] in {q["id"] for q in questions}]
    print("\n" + summary(records))
    return 0


if __name__ == "__main__":
    sys.exit(main())
