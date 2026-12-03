"""Cross-check the project's judge against Ragas faithfulness, claim by claim.

    python -m evals.ragas_check NAME     reads evals/results/NAME.jsonl (from run_full)
                                          writes evals/results/NAME.ragas.jsonl

Runs in its own environment, because Ragas brings LangChain, pandas and more, which the
project itself doesn't use (see evals/requirements-ragas.txt for the one-time setup).

For each draft claim, Ragas sees the claim and only the documents it cites, as our judge
does, plus the question (Ragas requires one; our judge doesn't see it). Both use the same
local model, so most disagreements come from the method, not the model. One known
difference: our judge also rejects, in code, a claim that states complaints as fact, a rule
Ragas doesn't have. Ragas counts a claim as supported only at a score of 1.0, because
our judge's "supported" means every part of the claim is supported.

Saved after every claim; run the same command again to resume.
"""

import argparse
import asyncio
import json
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psycopg

from evals.check_golden import GOLDEN, load
from evals.metrics import agreement
from evals.run_full import RESULTS, load_records
from vsrag.answer import document_block
from vsrag.config import settings
from vsrag.db import get_conn
from vsrag.documents import fetch_documents

# (question, claim, contexts) -> faithfulness score from 0.0 to 1.0 (NaN: no verdict)
Scorer = Callable[[str, str, list[str]], float]


def claims_to_check(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every draft claim in a run, with our judge's verdict on it."""
    items = []
    for record in records:
        claims = zip(record["draft_claims"], record["verdicts"], strict=True)
        for index, (claim, verdict) in enumerate(claims):
            items.append(
                {
                    "id": record["id"],
                    "claim": index,
                    "text": claim["text"],
                    "document_ids": claim["document_ids"],
                    "ours": verdict,
                }
            )
    return items


def run(
    conn: psycopg.Connection,
    records: list[dict[str, Any]],
    questions: dict[str, str],
    scorer: Scorer,
    path: Path,
) -> None:
    """Score each claim not already in `path`, appending one line per claim."""
    done = {(s["id"], s["claim"]) for s in load_scores(path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    for item in claims_to_check(records):
        if (item["id"], item["claim"]) in done:
            continue
        cited = fetch_documents(conn, item["document_ids"])
        value = scorer(questions[item["id"]], item["text"], [document_block(d) for d in cited])
        row = {
            "id": item["id"],
            "claim": item["claim"],
            "text": item["text"],
            "ours": item["ours"],
            "ragas": None if math.isnan(value) else value,  # JSON has no NaN
        }
        with path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{item['id']:4} claim {item['claim']}  ours={item['ours']!s:5}  ragas={value:.2f}")


def load_scores(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def verdict_pairs(scores: list[dict[str, Any]]) -> list[tuple[bool, bool]]:
    """(our verdict, Ragas verdict) per claim; claims Ragas couldn't score are left out."""
    return [(s["ours"], s["ragas"] >= 1.0) for s in scores if s["ragas"] is not None]


def ragas_scorer() -> Scorer:  # pragma: no cover - needs Ragas and Ollama; tried by hand
    """Ragas faithfulness, using the judge model through Ollama's OpenAI-compatible API."""
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # Ragas sends usage data by default
    from openai import AsyncOpenAI
    from ragas.llms.base import llm_factory
    from ragas.metrics.collections import Faithfulness

    client = AsyncOpenAI(base_url=f"{settings.ollama_url}/v1", api_key="unused-locally")
    # qwen3 "thinks" by default on this API: 205 tokens instead of 6 for a one-line reply,
    # and most Ragas calls ran out of tokens. Our own Ollama calls already turn it off.
    llm = llm_factory(settings.judge_model, client=client, temperature=0, reasoning_effort="none")
    metric = Faithfulness(llm=llm)
    loop = asyncio.new_event_loop()  # one loop for all calls: the client is tied to it

    def score(question: str, claim: str, contexts: list[str]) -> float:
        result = loop.run_until_complete(
            metric.ascore(user_input=question, response=claim, retrieved_contexts=contexts)
        )
        return float(result.value)

    return score


def main() -> int:  # pragma: no cover
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="the run_full results name, e.g. dev-final")
    args = parser.parse_args()

    records = load_records(RESULTS / f"{args.name}.jsonl")
    if not records:
        print(f"No results for {args.name!r}. Run: python -m evals.run_full {args.name}")
        return 1
    questions = {row["id"]: row["question"] for row in load(GOLDEN)[0]}
    path = RESULTS / f"{args.name}.ragas.jsonl"
    with get_conn() as conn:
        run(conn, records, questions, ragas_scorer(), path)

    scores = load_scores(path)
    pairs = verdict_pairs(scores)
    print(f"\n{len(pairs)} claims compared ({len(scores) - len(pairs)} Ragas couldn't score)")
    print(f"(ours, Ragas): {agreement(pairs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
