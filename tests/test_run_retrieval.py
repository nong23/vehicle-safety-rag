import time
from typing import Any

import psycopg
import pytest

from evals.run_retrieval import MODES, evaluate, make_search, retrieval_questions
from tests.sample_docs import PAINT, RECALL, STALL, VARIANT


def row(
    row_id: str,
    question: str,
    relevant: list[str],
    split: str = "dev",
    filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": row_id,
        "question": question,
        "split": split,
        "filters": filters or {},
        "relevant_document_ids": relevant,
    }


def test_only_questions_with_relevant_documents_in_the_split_are_used() -> None:
    rows = [
        row("a1", "q", [STALL]),
        row("u1", "q", []),  # unanswerable: nothing to find
        row("a2", "q", [PAINT], split="test"),  # other split
    ]
    assert [r["id"] for r in retrieval_questions(rows, "dev")] == ["a1"]


def test_scores_are_averaged_over_questions() -> None:
    ranked = {
        "a1": ["r1", "x2", "x3"],  # relevant r1 is 1st
        "a2": [f"x{n}" for n in range(1, 7)] + ["r2", "x8", "x9", "x10"],  # r2 is 7th; r3 missing
    }
    questions = [row("a1", "q", ["r1"]), row("a2", "q", ["r2", "r3"])]

    result = evaluate(questions, lambda question: ranked[question["id"]])

    assert result["questions"] == 2
    assert result["recall@5"] == pytest.approx((1 + 0) / 2)  # a2 has nothing in its top 5
    assert result["recall@10"] == pytest.approx((1 + 0.5) / 2)  # a2: 1 of 2 in its top 10
    assert result["mrr"] == pytest.approx((1 + 1 / 7) / 2)
    assert [q["id"] for q in result["per_question"]] == ["a1", "a2"]


def test_the_first_search_is_not_timed() -> None:
    # The first query of a setup is slow (cold caches, index pages read from disk). Timing it
    # would make whichever setup runs first look slow.
    calls = []

    def search(question: dict[str, Any]) -> list[str]:
        calls.append(question["id"])
        if len(calls) == 1:
            time.sleep(0.3)
        return ["r1"]

    result = evaluate([row("a1", "q", ["r1"])], search)

    assert result["median_ms"] < 100


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_finds_the_relevant_document(docs: psycopg.Connection, mode: str) -> None:
    search = make_search(docs, mode, VARIANT)
    assert search(row("a1", "Honda Accord engine stalled at highway speed", [STALL]))[0] == STALL


def test_filters_from_the_question_are_applied(docs: psycopg.Connection) -> None:
    # The pipeline's scope check turns "Honda Civic" into filters; retrieval must use them too,
    # or its scores wouldn't describe what the app actually searches.
    search = make_search(docs, "vector", VARIANT)
    assert search(row("a1", "Is the Honda Civic paint peeling?", [PAINT])) == [PAINT]


def test_filters_from_the_test_set_are_applied(docs: psycopg.Connection) -> None:
    search = make_search(docs, "vector", VARIANT)
    question = row(
        "a1", "Does the seat belt fail to latch?", [RECALL], filters={"source": "recall"}
    )
    assert search(question) == [RECALL]


def test_an_out_of_scope_question_finds_nothing(docs: psycopg.Connection) -> None:
    # The app would refuse it before searching, so retrieval counts it as finding nothing.
    search = make_search(docs, "hybrid", VARIANT)
    assert search(row("t1", "Do 2015 Mazda 3 brakes fail?", [STALL])) == []


def test_unknown_mode_is_rejected(docs: psycopg.Connection) -> None:
    with pytest.raises(ValueError):
        make_search(docs, "bm25", VARIANT)


def test_a_variant_that_is_not_embedded_yet_is_rejected(docs: psycopg.Connection) -> None:
    # Otherwise vector search returns nothing and the variant quietly scores 0.
    with pytest.raises(ValueError):
        make_search(docs, "vector", "minilm_prefixed")  # the test database has bge_prefixed only
