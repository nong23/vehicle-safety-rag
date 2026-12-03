import math
from pathlib import Path
from typing import Any

import psycopg

from evals.ragas_check import claims_to_check, load_scores, run, verdict_pairs
from tests.sample_docs import BRAKES, STALL

QUESTIONS = {"a1": "Does the Honda Accord engine stall?", "a2": "Do Accord brakes fail?"}


def saved(
    record_id: str, claims: list[tuple[str, list[str]]], verdicts: list[bool]
) -> dict[str, Any]:
    """A run_full record with only the fields this script reads."""
    return {
        "id": record_id,
        "draft_claims": [{"text": text, "document_ids": ids} for text, ids in claims],
        "verdicts": verdicts,
    }


STALL_RECORD = saved("a1", [("Owners report stalling.", [STALL])], [True])
TWO_CLAIMS = saved(
    "a2",
    [("Owners report brake failure.", [BRAKES]), ("Honda recalled it.", [BRAKES])],
    [True, False],
)


class FakeScorer:
    """Stands in for Ragas: returns set scores and records what it was given."""

    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.calls: list[tuple[str, str, list[str]]] = []

    def __call__(self, question: str, claim: str, contexts: list[str]) -> float:
        self.calls.append((question, claim, contexts))
        return self.scores[len(self.calls) - 1]


def test_every_draft_claim_is_checked_with_its_own_verdict() -> None:
    items = claims_to_check([STALL_RECORD, TWO_CLAIMS])
    assert [(i["id"], i["claim"], i["ours"]) for i in items] == [
        ("a1", 0, True),
        ("a2", 0, True),
        ("a2", 1, False),
    ]


def test_questions_without_claims_are_skipped() -> None:
    # Out of scope, or the model found nothing to claim: there is nothing to compare.
    assert claims_to_check([saved("u1", [], [])]) == []


def test_ragas_sees_only_the_documents_the_claim_cites(
    docs: psycopg.Connection, tmp_path: Path
) -> None:
    # The project's judge sees only the cited documents, so Ragas must see the same ones.
    scorer = FakeScorer([1.0])
    run(docs, [STALL_RECORD], QUESTIONS, scorer, tmp_path / "out.jsonl")

    question, claim, contexts = scorer.calls[0]
    assert (question, claim) == (QUESTIONS["a1"], "Owners report stalling.")
    assert len(contexts) == 1
    assert f'id="{STALL}"' in contexts[0]


def test_scores_are_saved_and_a_rerun_skips_them(docs: psycopg.Connection, tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    run(docs, [TWO_CLAIMS], QUESTIONS, FakeScorer([1.0, 0.5]), path)

    again = FakeScorer([])  # would fail with IndexError if called
    run(docs, [TWO_CLAIMS], QUESTIONS, again, path)

    assert again.calls == []
    assert [(s["id"], s["claim"], s["ours"], s["ragas"]) for s in load_scores(path)] == [
        ("a2", 0, True, 1.0),
        ("a2", 1, False, 0.5),
    ]


def test_a_nan_score_is_saved_as_none(docs: psycopg.Connection, tmp_path: Path) -> None:
    # Ragas returns NaN when it can't split the claim into statements. JSON has no NaN.
    path = tmp_path / "out.jsonl"
    run(docs, [STALL_RECORD], QUESTIONS, FakeScorer([math.nan]), path)
    assert load_scores(path)[0]["ragas"] is None


def test_verdict_pairs_count_only_a_full_score_as_supported() -> None:
    # Our judge's "supported" means every part is supported, so Ragas must score 1.0.
    scores = [
        {"ours": True, "ragas": 1.0},
        {"ours": True, "ragas": 0.5},  # Ragas found part of the claim unsupported
        {"ours": False, "ragas": 0.0},
        {"ours": True, "ragas": None},  # no Ragas verdict: left out
    ]
    assert verdict_pairs(scores) == [(True, True), (True, False), (False, False)]
