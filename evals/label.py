"""Hand-label a saved run (from run_full), one item at a time.

    python -m evals.label NAME answers     grade each answer the app could show
    python -m evals.label NAME claims      check a fixed random sample of judged claims

Answers: the app shows only the claims the judge supported, and thresholds only decide
whether that answer is shown, so each answer is graded once and the grade holds for every
threshold. Correct = it covers the question's expected points and says nothing false.

Claims: you see the claim and the documents it cites, not the judge's verdict (seeing it
would pull your label toward it). Afterwards, your labels are compared with the judge's.

Labels go to evals/results/NAME.labels.jsonl, saved after each one: stop with q, then run
the same command to carry on.
"""

import argparse
import json
import random
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evals.check_golden import GOLDEN, load
from evals.metrics import agreement
from evals.run_full import RESULTS, load_records
from vsrag.db import get_conn
from vsrag.documents import Document, fetch_documents

CLAIM_SAMPLE = 50
SEED = 11  # fixed, so a resumed run labels the same sample
SHOWN_CHARS = 700  # of each cited document

Docs = Callable[[list[str]], list[Document]]


def shown_claims(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The claims the app would show: the ones the judge supported."""
    return [c for c, ok in zip(record["draft_claims"], record["verdicts"], strict=True) if ok]


def answers_to_label(
    records: list[dict[str, Any]], labels: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Answerable questions with something to show and no label yet. Questions that should
    be refused need none: showing them anything is wrong, whatever it says."""
    done = {lab["id"] for lab in labels if lab["kind"] == "answer"}
    return [
        r for r in records if not r["should_abstain"] and shown_claims(r) and r["id"] not in done
    ]


def claims_to_label(
    records: list[dict[str, Any]], labels: list[dict[str, Any]], n: int = CLAIM_SAMPLE
) -> list[tuple[dict[str, Any], int]]:
    """A fixed random sample of `n` judged claims, minus the ones already labeled."""
    judged = [(r, i) for r in records for i in range(len(r["verdicts"]))]
    sample = random.Random(SEED).sample(judged, min(n, len(judged)))
    done = {(lab["id"], lab["claim"]) for lab in labels if lab["kind"] == "claim"}
    return [(r, i) for r, i in sample if (r["id"], i) not in done]


def judge_vs_you(
    records: list[dict[str, Any]], labels: list[dict[str, Any]]
) -> list[tuple[bool, bool]]:
    """(judge's verdict, your label) for every claim you labeled."""
    by_id = {r["id"]: r for r in records}
    return [
        (by_id[lab["id"]]["verdicts"][lab["claim"]], lab["supported"])
        for lab in labels
        if lab["kind"] == "claim"
    ]


def load_labels(path: Path) -> list[dict[str, Any]]:
    return load_records(path)  # the same JSON Lines format


def label[T](
    items: list[T],
    render: Callable[[T], str],
    to_label: Callable[[T, bool], dict[str, Any]],
    path: Path,
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> int:
    """Show each item and save a y/n label for it; s skips, q stops. Returns labels saved."""
    saved = 0
    for number, item in enumerate(items, start=1):
        show(f"\n===== {number} of {len(items)} =====\n{render(item)}")
        reply = ""
        while reply not in ("y", "n", "s", "q"):
            reply = ask("y = yes, n = no, s = skip, q = stop > ").strip().lower()
        if reply == "q":
            break
        if reply == "s":
            continue
        with path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(to_label(item, reply == "y"), ensure_ascii=False) + "\n")
        saved += 1
    return saved


def _documents(ids: list[str], docs: Docs) -> str:
    return "\n".join(
        f"  [{d.id}] {d.title}\n"
        + textwrap.indent(textwrap.shorten(d.body, SHOWN_CHARS, placeholder=" ..."), "    ")
        for d in docs(ids)
    )


def render_answer(record: dict[str, Any], row: dict[str, Any], docs: Docs) -> str:
    claims = shown_claims(record)
    ids = list(dict.fromkeys(i for c in claims for i in c["document_ids"]))
    return "\n".join(
        [
            f"Question ({record['id']}): {row['question']}",
            "Expected points: " + "; ".join(row["expected_points"]),
            "Answer shown:",
            *(f"  {n}. {c['text']}  {c['document_ids']}" for n, c in enumerate(claims, 1)),
            "Cited documents:",
            _documents(ids, docs),
            "Correct? (covers the expected points and says nothing false)",
        ]
    )


def render_claim(record: dict[str, Any], index: int, row: dict[str, Any], docs: Docs) -> str:
    claim = record["draft_claims"][index]
    return "\n".join(
        [
            f"Question ({record['id']}): {row['question']}",
            f"Claim: {claim['text']}",
            "Cited documents:",
            _documents(claim["document_ids"], docs),
            "Supported? Every part must be in the cited documents, and a claim citing only",
            "complaints must say who reports it ('owners report...'): complaints are unverified.",
        ]
    )


def main() -> int:  # pragma: no cover
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="the run to label: evals/results/NAME.jsonl")
    parser.add_argument("kind", choices=["answers", "claims"])
    parser.add_argument("--n", type=int, default=CLAIM_SAMPLE, help="claims to sample")
    args = parser.parse_args()

    records = load_records(RESULTS / f"{args.name}.jsonl")
    if not records:
        print(f"No results in evals/results/{args.name}.jsonl: run run_full first.")
        return 1
    rows, errors = load(GOLDEN)
    if errors:
        print("\n".join(errors))
        return 1
    golden = {r["id"]: r for r in rows}
    path = RESULTS / f"{args.name}.labels.jsonl"
    labels = load_labels(path)

    with get_conn() as conn:

        def docs(ids: list[str]) -> list[Document]:
            return fetch_documents(conn, ids)

        if args.kind == "answers":
            answers = answers_to_label(records, labels)
            saved = label(
                answers,
                lambda r: render_answer(r, golden[r["id"]], docs),
                lambda r, yes: {"kind": "answer", "id": r["id"], "correct": yes},
                path,
            )
        else:
            claims = claims_to_label(records, labels, args.n)
            saved = label(
                claims,
                lambda item: render_claim(item[0], item[1], golden[item[0]["id"]], docs),
                lambda item, yes: {
                    "kind": "claim",
                    "id": item[0]["id"],
                    "claim": item[1],
                    "supported": yes,
                },
                path,
            )

    print(f"\n{saved} labels saved to {path}")
    if args.kind == "claims":
        pairs = judge_vs_you(records, load_labels(path))
        if pairs:
            print(f"Judge (first) vs. you (second), {len(pairs)} claims: {agreement(pairs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
