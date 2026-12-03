"""A list of questions as a text file holds it: one question per line.

The one rule shared by the ``query`` CLI and the SPA's question-list runs, so a
file answers the same questions whichever way it is run. The SPA mirrors it in
``frontend/src/lib/questionList.ts`` for its preview; the server's count is the
one a run is held to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Line breaks as a text editor writes them; ``str.splitlines`` would also break on form feeds and Unicode separators.
_LINE_BREAK = re.compile(r"\r\n|\r|\n")


def parse_question_lines(text: str) -> list[str]:
    """Split a question list into its questions.

    A byte-order mark is dropped, every line is stripped, and blank lines are
    skipped. Nothing else is interpreted: a line starting with ``#`` is a
    question (it may open with a hashtag), and a question asked twice is asked
    twice.

    Args:
        text (str): The file's text.

    Returns:
        list[str]: The questions, in the file's order.
    """
    lines = _LINE_BREAK.split(text.removeprefix("\ufeff"))
    return [line.strip() for line in lines if line.strip()]


@dataclass(frozen=True)
class QuestionListRefusal:
    """Why a question list cannot be run, by code.

    Attributes:
        code (str): ``empty``, ``too_many`` or ``too_long``.
        limit (int | None): The limit exceeded, for ``too_many`` and ``too_long``.
        index (int | None): The 1-based number of the first question too long.
    """

    code: str
    limit: int | None = None
    index: int | None = None


def check_question_list(questions: list[str], *, max_questions: int, max_chars: int) -> QuestionListRefusal | None:
    """Hold a question list to the deployment's limits.

    A list over a limit is refused whole, never cut: a run of the first N
    questions would read as the run of the file.

    Args:
        questions (list[str]): The questions, as :func:`parse_question_lines` returns them.
        max_questions (int): Most questions a run may hold.
        max_chars (int): Most characters one question may hold.

    Returns:
        QuestionListRefusal | None: Why the list cannot run, or ``None`` when it can.
    """
    if not questions:
        return QuestionListRefusal("empty")
    if len(questions) > max_questions:
        return QuestionListRefusal("too_many", limit=max_questions)
    for number, question in enumerate(questions, start=1):
        if len(question) > max_chars:
            return QuestionListRefusal("too_long", limit=max_chars, index=number)
    return None
