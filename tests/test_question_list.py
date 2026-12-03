"""The one rule a question list is split by, and the limits a run holds it to. All questions are invented."""

from __future__ import annotations

import pytest

from docint.utils.question_list import QuestionListRefusal, check_question_list, parse_question_lines


def test_every_non_blank_line_is_one_question_in_order() -> None:
    """Lines are stripped, blank ones skipped, line breaks of every editor understood."""
    text = "Who signed the minutes?\r\n\r\n   When was the pier closed?  \n\n\rWhere did the ferry dock?\n"

    assert parse_question_lines(text) == [
        "Who signed the minutes?",
        "When was the pier closed?",
        "Where did the ferry dock?",
    ]


def test_a_byte_order_mark_is_not_part_of_the_first_question() -> None:
    """A file saved with a BOM asks its first question as typed."""
    assert parse_question_lines("\ufeffWho signed the minutes?\nWhen?") == ["Who signed the minutes?", "When?"]


def test_nothing_else_is_interpreted() -> None:
    """A line opening with a hashtag is a question, and a question asked twice is asked twice."""
    text = "#harbour Which posts use the tag?\nWhen?\nWhen?"

    assert parse_question_lines(text) == ["#harbour Which posts use the tag?", "When?", "When?"]


def test_a_form_feed_does_not_split_a_question() -> None:
    """Only the line breaks an editor writes split; ``str.splitlines`` would split on more."""
    assert parse_question_lines("Who\x0csigned?") == ["Who\x0csigned?"]


@pytest.mark.parametrize(
    ("questions", "refusal"),
    [
        ([], QuestionListRefusal("empty")),
        (["a?", "b?", "c?"], QuestionListRefusal("too_many", limit=2)),
        (["short?", "x" * 11], QuestionListRefusal("too_long", limit=10, index=2)),
    ],
    ids=["empty", "too many", "too long"],
)
def test_a_list_over_a_limit_is_refused_whole(questions: list[str], refusal: QuestionListRefusal) -> None:
    """Refused with the limit and the first long question's number, never cut to fit.

    Args:
        questions (list[str]): The list.
        refusal (QuestionListRefusal): Why it is refused.
    """
    assert check_question_list(questions, max_questions=2, max_chars=10) == refusal


def test_a_list_at_its_limits_runs() -> None:
    """Exactly the limits is within them."""
    assert check_question_list(["x" * 10, "y" * 10], max_questions=2, max_chars=10) is None
