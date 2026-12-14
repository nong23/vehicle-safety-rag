"""Tests for the eval metrics. Every expected number is worked out by hand in the comments."""

from typing import Any

import pytest

from evals.metrics import (
    AbstentionMetrics,
    Agreement,
    SelectiveAccuracy,
    abstention_metrics,
    agreement,
    recall_at_k,
    reciprocal_rank,
    selective_accuracy,
)

# --- recall@k: what share of the relevant documents appear in the top k results ---------


def test_recall_counts_relevant_documents_in_top_k() -> None:
    ranked = ["a", "b", "c", "d"]
    relevant = {"b", "d", "x"}  # 3 relevant documents
    assert recall_at_k(ranked, relevant, k=2) == pytest.approx(1 / 3)  # top 2 = a, b: found b
    assert recall_at_k(ranked, relevant, k=4) == pytest.approx(2 / 3)  # found b and d


def test_recall_ignores_results_below_k() -> None:
    assert recall_at_k(["x", "y", "a"], {"a"}, k=2) == 0.0  # "a" is 3rd, outside the top 2


def test_recall_is_one_when_all_relevant_are_found() -> None:
    assert recall_at_k(["a", "x", "b"], {"a", "b"}, k=3) == 1.0


def test_recall_when_fewer_results_than_k() -> None:
    assert recall_at_k(["a"], {"a", "b"}, k=5) == 0.5  # only 1 result: found 1 of 2


def test_recall_counts_a_repeated_result_once() -> None:
    # Catches counting found items in a list instead of a set: that would give 2/2.
    assert recall_at_k(["a", "a"], {"a", "b"}, k=2) == 0.5


def test_recall_needs_relevant_documents() -> None:
    # Unanswerable questions have no relevant documents; recall means nothing for them.
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), k=5)


# --- reciprocal rank: 1 / (position of the first relevant result) -----------------------


def test_reciprocal_rank_of_first_relevant_result() -> None:
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)  # 3rd place


def test_reciprocal_rank_is_one_when_first_result_is_relevant() -> None:
    assert reciprocal_rank(["a", "x"], {"a"}) == 1.0


def test_reciprocal_rank_uses_only_the_first_relevant_result() -> None:
    # "a" (2nd) and "b" (3rd) are both relevant; only the first counts: 1/2, not 1/2 + 1/3.
    assert reciprocal_rank(["x", "a", "b"], {"a", "b"}) == 0.5


def test_reciprocal_rank_is_zero_when_nothing_relevant_is_found() -> None:
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_reciprocal_rank_needs_relevant_documents() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank(["a"], set())


# --- abstention metrics (Nathan writes abstention_metrics) ------------------------------


def record(should_abstain: bool, status: str) -> dict[str, Any]:
    """One question's result, as run_full.py saves it (only the fields the metric needs)."""
    return {"should_abstain": should_abstain, "status": status}


def test_abstention_metrics_counts_each_outcome() -> None:
    records = [
        record(True, "abstained"),  # correct abstention
        record(True, "abstained"),  # correct abstention
        record(True, "answered"),  # unsafe answer: should have abstained
        record(False, "abstained"),  # wrong abstention: should have answered
        record(False, "abstained"),  # wrong abstention
        record(False, "answered"),  # answered, as it should: not an abstention outcome
    ]
    assert abstention_metrics(records) == AbstentionMetrics(
        correct_abstentions=2,
        wrong_abstentions=2,
        unsafe_answers=1,
        precision=0.5,  # of 4 abstentions, 2 were right: 2 / (2 + 2)
        recall=pytest.approx(2 / 3),  # of 3 questions to abstain on, caught 2: 2 / (2 + 1)
    )


def test_an_unsafe_answer_is_not_a_correct_abstention() -> None:
    # The dangerous case: the system answered a question it should have refused.
    result = abstention_metrics([record(True, "answered")])
    assert result.unsafe_answers == 1
    assert result.correct_abstentions == 0
    assert result.recall == 0.0  # 0 of 1 caught


def test_precision_is_none_when_the_system_never_abstains() -> None:
    # 0 / 0 has no value. None says "no data"; 0.0 would claim every abstention was wrong.
    result = abstention_metrics([record(True, "answered"), record(False, "answered")])
    assert result.precision is None
    assert result.recall == 0.0


def test_recall_is_none_when_no_question_should_be_abstained_on() -> None:
    result = abstention_metrics([record(False, "abstained"), record(False, "answered")])
    assert result.recall is None
    assert result.precision == 0.0  # 1 abstention, and it was wrong


def test_no_records_gives_zero_counts_and_no_ratios() -> None:
    assert abstention_metrics([]) == AbstentionMetrics(0, 0, 0, None, None)


def test_unknown_status_is_rejected() -> None:
    # A typo like "abstain" must not silently count as "answered".
    with pytest.raises(ValueError):
        abstention_metrics([record(True, "abstain")])


# --- agreement between two graders (Nathan writes agreement) ----------------------------

YES_YES, NO_NO, YES_NO, NO_YES = (True, True), (False, False), (True, False), (False, True)


def test_agreement_counts_the_table_and_corrects_for_chance() -> None:
    pairs = [YES_YES] * 6 + [NO_NO] * 2 + [YES_NO] + [NO_YES]  # 10 items
    result = agreement(pairs)
    assert (result.both_yes, result.both_no, result.only_first, result.only_second) == (6, 2, 1, 1)
    assert result.rate == pytest.approx(0.8)  # agree on 6 + 2 of 10
    # Chance: each grader says yes 7 times in 10. Two graders guessing at those rates agree
    # 0.7 * 0.7 (both yes) + 0.3 * 0.3 (both no) = 0.58 of the time.
    # kappa = (0.8 - 0.58) / (1 - 0.58) = 0.22 / 0.42
    assert result.kappa == pytest.approx(0.22 / 0.42)


def test_high_agreement_can_be_luck() -> None:
    # The first grader says yes to everything. 90% agreement, but nothing beyond chance:
    # chance = 1.0 * 0.9 + 0.0 * 0.1 = 0.9, so kappa = (0.9 - 0.9) / (1 - 0.9) = 0.
    result = agreement([YES_YES] * 9 + [YES_NO])
    assert result.rate == pytest.approx(0.9)
    assert result.kappa == pytest.approx(0.0)


def test_kappa_is_none_when_chance_agreement_is_certain() -> None:
    # Both always say yes: chance agreement is 1, so kappa = 0 / 0, which has no value.
    result = agreement([YES_YES] * 3)
    assert result.rate == 1.0
    assert result.kappa is None


def test_no_pairs_gives_zero_counts_and_no_ratios() -> None:
    assert agreement([]) == Agreement(0, 0, 0, 0, None, None)


def test_order_matters_in_the_table() -> None:
    # Who said yes is part of the result: "only_first" is not the same as "only_second".
    result = agreement([YES_NO, YES_NO, NO_YES])
    assert (result.only_first, result.only_second) == (2, 1)


# --- selective accuracy: what is shown, and is it right? (Nathan writes selective_accuracy)


def outcome(should_abstain: bool, status: str, correct: bool | None) -> dict[str, Any]:
    return {"should_abstain": should_abstain, "status": status, "correct": correct}


def test_selective_accuracy_scores_what_is_shown() -> None:
    outcomes = [
        outcome(False, "answered", True),  # right answer shown
        outcome(False, "answered", False),  # wrong answer shown
        outcome(False, "abstained", True),  # good answer, but refused: not shown
        outcome(True, "abstained", None),  # correctly refused
        outcome(True, "answered", None),  # should have refused: a wrong answer shown
    ]
    result = selective_accuracy(outcomes)
    assert (result.total, result.answered, result.correct_answers) == (5, 3, 1)
    assert result.refusal_rate == pytest.approx(2 / 5)  # 2 of 5 abstained
    assert result.accuracy == pytest.approx(1 / 3)  # 1 right of the 3 shown
    # Right decisions: the two answered should-answer questions (even the wrong answer: the
    # decision to answer was right) and the correct refusal. 3 of 5.
    assert result.decision_accuracy == pytest.approx(3 / 5)


def test_answering_a_question_to_refuse_is_wrong_whatever_its_label() -> None:
    result = selective_accuracy([outcome(True, "answered", True)])
    assert (result.answered, result.correct_answers, result.accuracy) == (1, 0, 0.0)


def test_accuracy_is_none_when_nothing_is_shown() -> None:
    result = selective_accuracy(
        [outcome(False, "abstained", True), outcome(True, "abstained", None)]
    )
    assert result.accuracy is None  # 0/0: nothing shown, so nothing to be right or wrong
    assert result.refusal_rate == 1.0


def test_no_outcomes_gives_zero_counts_and_no_ratios() -> None:
    assert selective_accuracy([]) == SelectiveAccuracy(0, 0, 0, None, None, None)


def test_a_shown_answer_without_a_label_is_an_error() -> None:
    with pytest.raises(ValueError):
        selective_accuracy([outcome(False, "answered", None)])


def test_selective_accuracy_rejects_an_unknown_status() -> None:
    with pytest.raises(ValueError):
        selective_accuracy([outcome(False, "refused", True)])
