from pathlib import Path
from typing import Any

from evals.label import (
    answers_to_label,
    claims_to_label,
    judge_vs_you,
    label,
    load_labels,
    shown_claims,
)


def record(row_id: str, verdicts: list[bool], should_abstain: bool = False) -> dict[str, Any]:
    """A saved run_full record with one claim per verdict, each citing complaint:1."""
    return {
        "id": row_id,
        "should_abstain": should_abstain,
        "draft_claims": [
            {"text": f"Owners report {n}.", "document_ids": ["complaint:1"]}
            for n in range(len(verdicts))
        ],
        "verdicts": verdicts,
    }


def replies(*answers: str) -> Any:
    """Stands in for input(): returns the given answers in order."""
    queue = list(answers)
    return lambda prompt: queue.pop(0)


def test_shown_claims_are_the_ones_the_judge_supported() -> None:
    # The app shows only supported claims, whatever the thresholds: that's what gets graded.
    assert [c["text"] for c in shown_claims(record("a1", [True, False, True]))] == [
        "Owners report 0.",
        "Owners report 2.",
    ]


def test_only_answers_the_app_could_show_need_a_label() -> None:
    records = [
        record("a1", [True]),
        record("a2", [False]),  # nothing supported: never shown at any threshold
        record("u1", [True], should_abstain=True),  # shown answers here are wrong anyway
        record("a3", []),  # no claims: never shown
        record("a4", [True]),  # already labeled
    ]
    labels = [{"kind": "answer", "id": "a4", "correct": True}]
    assert [r["id"] for r in answers_to_label(records, labels)] == ["a1"]


def test_the_claim_sample_is_the_same_on_every_run() -> None:
    records = [record(f"a{n}", [True, False]) for n in range(10)]  # 20 claims
    first = claims_to_label(records, [], n=5)
    assert len(first) == 5
    assert claims_to_label(records, [], n=5) == first  # fixed seed: same claims again

    # Resuming skips the labeled ones and doesn't draw new claims in their place.
    done_id, done_index = first[0][0]["id"], first[0][1]
    labels = [{"kind": "claim", "id": done_id, "claim": done_index, "supported": True}]
    assert claims_to_label(records, labels, n=5) == first[1:]


def test_label_saves_each_answer_and_stops_at_q(tmp_path: Path) -> None:
    path = tmp_path / "run.labels.jsonl"
    items = ["a1", "a2", "a3", "a4"]

    def to_label(item: str, yes: bool) -> dict[str, Any]:
        return {"kind": "answer", "id": item, "correct": yes}

    saved = label(items, str, to_label, path, replies("y", "s", "n", "q"), print)

    assert saved == 2  # a1 yes, a2 skipped, a3 no, then quit before a4
    assert load_labels(path) == [to_label("a1", True), to_label("a3", False)]


def test_label_asks_again_after_an_unknown_reply(tmp_path: Path) -> None:
    path = tmp_path / "run.labels.jsonl"
    saved = label(
        ["a1"],
        str,
        lambda item, yes: {"kind": "answer", "id": item, "correct": yes},
        path,
        replies("maybe", "y"),
        print,
    )
    assert saved == 1


def test_judge_vs_you_pairs_each_labeled_claim() -> None:
    records = [record("a1", [True, False])]
    labels = [
        {"kind": "claim", "id": "a1", "claim": 1, "supported": True},
        {"kind": "answer", "id": "a1", "correct": True},  # not a claim label: ignored
    ]
    assert judge_vs_you(records, labels) == [(False, True)]  # (judge, you)


def test_no_labels_file_means_no_labels(tmp_path: Path) -> None:
    assert load_labels(tmp_path / "missing.labels.jsonl") == []
