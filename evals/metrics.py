"""Scores for the eval runs.

Retrieval (no LLM needed): did search find the documents a human marked as relevant?
    recall_at_k       what share of the relevant documents made it into the top k
    reciprocal_rank   1 / position of the first relevant result (averaged, this is MRR)

Abstention: did the system refuse the right questions?
    abstention_metrics   counts each outcome, then precision and recall of abstaining

Agreement: do two graders give the same yes/no verdicts? (judge vs. Ragas, judge vs. you)
    agreement            the 2x2 table, plain agreement, and Cohen's kappa
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


def recall_at_k(ranked: list[str], relevant: Iterable[str], k: int) -> float:
    """Share of `relevant` document ids found in the first `k` of `ranked`."""
    wanted = _non_empty_set(relevant)
    found = wanted & set(ranked[:k])  # a set, so a repeated result counts once
    return len(found) / len(wanted)


def reciprocal_rank(ranked: list[str], relevant: Iterable[str]) -> float:
    """1 / (1-based position of the first relevant id in `ranked`); 0.0 if none is there."""
    wanted = _non_empty_set(relevant)
    for position, doc_id in enumerate(ranked, start=1):
        if doc_id in wanted:
            return 1 / position
    return 0.0


def _non_empty_set(relevant: Iterable[str]) -> set[str]:
    wanted = set(relevant)
    if not wanted:
        # Unanswerable questions have nothing to find; leave them out of retrieval scores.
        raise ValueError("retrieval metrics need at least one relevant document id")
    return wanted


@dataclass(frozen=True)
class AbstentionMetrics:
    correct_abstentions: int  # should abstain, and did
    wrong_abstentions: int  # should answer, but abstained
    unsafe_answers: int  # should abstain, but answered: the dangerous mistake
    precision: float | None  # of all abstentions, the share that were right (None: none)
    recall: float | None  # of questions to abstain on, the share caught (None: none)


def abstention_metrics(records: list[dict[str, Any]]) -> AbstentionMetrics:
    """Score abstentions. Each record has "should_abstain" (bool, from golden.jsonl) and
    "status" ("answered" or "abstained", from the pipeline). Any other status is an error."""
    # Task 10: Nathan writes this.
    # An empty list is a valid input, and should return an AbstentionMetrics with all counts 0
    # and precision/recall None by the end of the function.
    correct, wrong, unsafe = 0, 0, 0
    # loop through each record (dict) in the list and check the status and should_abstain
    # values to update the counts
    for record in records:
        if record["status"] not in ("answered", "abstained"):
            raise ValueError(f"unexpected status found: {record['status']!r} in {record}")
        if record["should_abstain"] is True and record["status"] == "abstained":
            correct += 1
        elif record["should_abstain"] is False and record["status"] == "abstained":
            wrong += 1
        elif record["should_abstain"] is True and record["status"] == "answered":
            unsafe += 1
    # None when there were no abstentions: nothing to score (0.0 would mean all were wrong).
    total_abstentions = correct + wrong
    precision = correct / total_abstentions if total_abstentions != 0 else None

    # None when no question should be abstained on: nothing to score.
    recall_denominator = correct + unsafe
    recall = correct / recall_denominator if recall_denominator != 0 else None

    return AbstentionMetrics(
        correct_abstentions=correct,
        wrong_abstentions=wrong,
        unsafe_answers=unsafe,
        precision=precision,
        recall=recall,
    )


@dataclass(frozen=True)
class Agreement:
    both_yes: int  # both graders said "supported"
    both_no: int  # both said "not supported"
    only_first: int  # the first said yes, the second said no
    only_second: int  # the first said no, the second said yes
    rate: float | None  # share of items where they agree (None: no items)
    kappa: float | None  # agreement corrected for chance (None: no items, or 0/0)


def agreement(pairs: list[tuple[bool, bool]]) -> Agreement:
    """Compare two graders' verdicts. Each pair is (first grader, second grader) for one item."""
    # Task 10: Nathan writes this.
    for pair in pairs:
        if (
            not isinstance(pair, tuple)
            or len(pair) != 2
            or not all(isinstance(x, bool) for x in pair)
        ):
            raise ValueError(f"unexpected pair found: {pair!r}")
    both_yes = sum(1 for first, second in pairs if first and second)
    both_no = sum(1 for first, second in pairs if not first and not second)
    only_first = sum(1 for first, second in pairs if first and not second)
    only_second = sum(1 for first, second in pairs if not first and second)
    total = len(pairs)
    rate = (both_yes + both_no) / total if total != 0 else None
    # Cohen's kappa: https://en.wikipedia.org/wiki/Cohen%27s_kappa
    p_yes_first = (both_yes + only_first) / total if total != 0 else 0
    p_yes_second = (both_yes + only_second) / total if total != 0 else 0
    p_no_first = (both_no + only_second) / total if total != 0 else 0
    p_no_second = (both_no + only_first) / total if total != 0 else 0
    p_e = p_yes_first * p_yes_second + p_no_first * p_no_second
    kappa = (rate - p_e) / (1 - p_e) if rate is not None and (1 - p_e) != 0 else None
    return Agreement(
        both_yes=both_yes,
        both_no=both_no,
        only_first=only_first,
        only_second=only_second,
        rate=rate,
        kappa=kappa,
    )
