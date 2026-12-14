import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psycopg
import pytest

from evals.run_full import (
    OPEN_GATES,
    apply_gates,
    load_records,
    run,
    score,
    selective_score,
    summary,
    to_record,
)
from tests.fake_llm import FakeLLM
from tests.test_pipeline import BRAKE_CLAIM, QUESTION, STALL_CLAIM, scripted
from vsrag.llm import LLMUnavailableError
from vsrag.pipeline import PipelineConfig, ask
from vsrag.search import SearchFilters

OUT_OF_SCOPE = "Do 2015 Mazda 3 brakes fail?"

# (min_similarity, min_supported_ratio) pairs that each change the outcome of some scenario.
THRESHOLDS = [(0.0, 0.5), (0.0, 1.0), (0.65, 0.5), (0.99, 0.5)]

SCENARIOS: dict[str, tuple[str, Callable[[], FakeLLM]]] = {
    "out of scope": (OUT_OF_SCOPE, lambda: scripted([STALL_CLAIM])),
    "answered": (QUESTION, lambda: scripted([STALL_CLAIM])),
    "no claims": (QUESTION, lambda: scripted([])),
    "no claim supported": (QUESTION, lambda: scripted([STALL_CLAIM], supported=set())),
    "half supported": (
        QUESTION,
        lambda: scripted([STALL_CLAIM, BRAKE_CLAIM], supported={STALL_CLAIM["text"]}),
    ),
}


def golden_row(question: str, row_id: str = "q1", should_abstain: bool = False) -> dict[str, Any]:
    return {
        "id": row_id,
        "question": question,
        "category": "tricky",
        "split": "dev",
        "filters": {},
        "should_abstain": should_abstain,
    }


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_gates_applied_later_match_the_pipeline(docs: psycopg.Connection, scenario: str) -> None:
    # The whole point of method B: one run with the gates open, then any thresholds applied
    # to the saved record give the same outcome as running the pipeline with them.
    question, make_llm = SCENARIOS[scenario]
    open_result = ask(docs, question, SearchFilters(), make_llm(), OPEN_GATES)
    record = json.loads(json.dumps(to_record(golden_row(question), open_result)))  # as saved

    for min_similarity, min_supported_ratio in THRESHOLDS:
        config = PipelineConfig(
            min_similarity=min_similarity, min_supported_ratio=min_supported_ratio
        )
        real = ask(docs, question, SearchFilters(), make_llm(), config)
        assert apply_gates(record, min_similarity, min_supported_ratio) == (
            real.status,
            real.abstain_reason,
        ), (min_similarity, min_supported_ratio)


def test_run_saves_one_record_per_question(docs: psycopg.Connection, tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    questions = [golden_row(QUESTION, "a1"), golden_row(OUT_OF_SCOPE, "u1", should_abstain=True)]

    run(docs, questions, scripted([STALL_CLAIM]), path)

    records = load_records(path)
    assert [r["id"] for r in records] == ["a1", "u1"]
    answered = records[0]
    assert answered["should_abstain"] is False
    assert answered["draft_claims"] == [STALL_CLAIM]
    assert answered["verdicts"] == [True]
    assert answered["hits"]  # the search results, for retrieval scores later
    assert records[1]["open_abstain_reason"] == "out_of_scope"


def test_run_skips_questions_already_saved(docs: psycopg.Connection, tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    questions = [golden_row(QUESTION, "a1")]
    run(docs, questions, scripted([STALL_CLAIM]), path)

    again = FakeLLM(LLMUnavailableError("would fail if called"))
    run(docs, questions, again, path)  # resuming a finished run does nothing

    assert again.calls == []
    assert len(load_records(path)) == 1


def test_progress_is_kept_when_the_llm_goes_down(docs: psycopg.Connection, tmp_path: Path) -> None:
    second = "Does the Honda Accord brake fail?"

    def reply(model: str, system: str, user: str) -> dict[str, Any]:
        if second in user:
            raise LLMUnavailableError("Ollama stopped")
        return scripted([STALL_CLAIM]).chat_json(model, system, user)

    path = tmp_path / "run.jsonl"
    with pytest.raises(LLMUnavailableError):
        run(docs, [golden_row(QUESTION, "a1"), golden_row(second, "a2")], FakeLLM(reply), path)

    assert [r["id"] for r in load_records(path)] == ["a1"]  # the first question is kept


def test_run_refuses_to_mix_setups_in_one_file(docs: psycopg.Connection, tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    # Results from two different models in one file would be scored as if they were one run.
    run(docs, [golden_row(QUESTION, "a1")], scripted([STALL_CLAIM]), path, setup={"m": "one"})

    with pytest.raises(ValueError):
        run(docs, [golden_row(QUESTION, "a2")], scripted([STALL_CLAIM]), path, setup={"m": "two"})


def test_run_refuses_to_mix_splits_in_one_file(docs: psycopg.Connection, tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    run(docs, [golden_row(QUESTION, "a1")], scripted([STALL_CLAIM]), path)
    test_row = golden_row(QUESTION, "t1") | {"split": "test"}

    # Thresholds are tuned on a whole file: test questions in it would leak into the tuning.
    with pytest.raises(ValueError):
        run(docs, [test_row], scripted([STALL_CLAIM]), path)
    assert [r["id"] for r in load_records(path)] == ["a1"]


def test_summary_of_an_empty_run() -> None:
    assert summary([]) == "0 questions"  # e.g. --limit 0: no median to report


def saved(should_abstain: bool, similarity: float, verdicts: list[bool]) -> dict[str, Any]:
    """A hand-made saved record: one hit, one claim per verdict."""
    return {
        "should_abstain": should_abstain,
        "open_abstain_reason": None,
        "hits": [{"document_id": "complaint:1", "rank": 1, "similarity": similarity}],
        "draft_claims": [
            {"text": f"Owners report {n}.", "document_ids": ["complaint:1"]}
            for n in range(len(verdicts))
        ],
        "verdicts": verdicts,
    }


def test_score_applies_the_thresholds() -> None:
    records = [saved(False, 0.70, [True]), saved(True, 0.60, [True])]

    loose = score(records, min_similarity=0.65, min_supported_ratio=0.5)
    # 0.70 passes, 0.60 doesn't: the second question is correctly refused.
    assert (loose.correct_abstentions, loose.wrong_abstentions, loose.unsafe_answers) == (1, 0, 0)

    strict = score(records, min_similarity=0.75, min_supported_ratio=0.5)
    # Now both are refused: the first one wrongly.
    assert (strict.correct_abstentions, strict.wrong_abstentions) == (1, 1)


def test_a_hit_without_similarity_does_not_pass_gate_1() -> None:
    record = saved(False, 0.9, [True])
    record["hits"][0]["similarity"] = None  # found by keyword search only
    assert apply_gates(record, 0.0, 0.5) == ("abstained", "weak_retrieval")


def test_selective_score_joins_your_answer_labels() -> None:
    records = [
        saved(False, 0.70, [True]) | {"id": "a1"},
        saved(False, 0.60, [True]) | {"id": "a2"},
        saved(True, 0.80, [True]) | {"id": "u1"},  # should be refused: needs no label
        saved(False, 0.90, [False]) | {"id": "a3"},  # nothing supported: never shown, no label
    ]
    labels = [
        {"kind": "answer", "id": "a1", "correct": True},
        {"kind": "answer", "id": "a2", "correct": False},
        {"kind": "claim", "id": "a1", "claim": 0, "supported": True},  # not an answer label
    ]

    strict = selective_score(records, labels, min_similarity=0.65, min_supported_ratio=0.5)
    # a1 shown and right; a2 refused (0.60 < 0.65); u1 shown, so wrong; a3 refused.
    assert (strict.answered, strict.correct_answers) == (2, 1)
    assert strict.refusal_rate == pytest.approx(2 / 4)

    loose = selective_score(records, labels, min_similarity=0.0, min_supported_ratio=0.5)
    # Now a2's wrong answer is shown too: 1 right of 3 shown.
    assert loose.accuracy == pytest.approx(1 / 3)
