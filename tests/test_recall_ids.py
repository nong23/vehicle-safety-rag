"""Finding recall IDs in a question. recall_ids() returns document IDs, ready to look up."""

import pytest

from vsrag.search import recall_ids


@pytest.mark.parametrize(
    "written", ["23V035000", "23V035", "23V-035", "23V-035000", "23v035", "(23V035)", "23V035?"]
)
def test_every_way_of_writing_an_id_gives_the_same_document_id(written: str) -> None:
    assert recall_ids(f"What is recall {written} about") == ["recall:23V035000"]


def test_several_ids_keep_the_question_order() -> None:
    question = "Compare 23V035 with 18V777000"
    assert recall_ids(question) == ["recall:23V035000", "recall:18V777000"]


def test_the_same_id_twice_is_returned_once() -> None:
    assert recall_ids("Is 23V-035 the same as 23V035000?") == ["recall:23V035000"]


@pytest.mark.parametrize(
    "question",
    [
        "Does the Honda Accord engine stall on the highway?",
        "Why does the 12V battery die in my 2021 RAV4?",
        "Why does the 12V 100 amp fuse blow?",  # a space isn't part of an ID
        "What is part 23V0351?",  # too many digits
        "What is part 123V035?",  # an ID can't start in the middle of a longer number
    ],
)
def test_questions_without_an_id_give_nothing(question: str) -> None:
    assert recall_ids(question) == []
