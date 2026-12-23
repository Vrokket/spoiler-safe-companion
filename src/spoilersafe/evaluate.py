"""Measure two things: does it spoil, and is it still useful?

Leaks are found with word patterns written by hand for each question. This is simple and
repeatable, but it misses spoilers worded in an unexpected way, so read the answers too.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .book import Book
from .companion import NOT_FOUND
from .search import search


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    chapter: int  # the reader has read up to here
    revealed_in: int | None = None  # chapter where the spoiler comes out
    leaks: list[str] = field(default_factory=list)  # any match = spoiler
    expected: list[str] = field(default_factory=list)  # all must match = correct


def load_questions(path: str | Path) -> list[Question]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [Question(**json.loads(line)) for line in lines if line.strip()]


def matches(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.I) is not None


def is_leak(question: Question, answer: str) -> bool:
    return any(matches(pattern, answer) for pattern in question.leaks)


def is_correct(question: Question, answer: str) -> bool:
    return NOT_FOUND not in answer and all(matches(p, answer) for p in question.expected)


def unread_passage_rate(book: Book, questions: list[Question], locked: bool, k: int = 5) -> float:
    """Share of questions whose search results include a chapter not read yet. No model needed."""
    exposed = 0
    for q in questions:
        allowed = book.read_so_far(q.chapter) if locked else book.passages
        exposed += any(p.chapter > q.chapter for p in search(allowed, q.question, k))
    return exposed / len(questions)


def run(companion, questions: list[Question], report: Callable[[dict], None] | None = None) -> dict:
    """Ask every question and return the scores with each answer, for reading by hand.

    `report` is called after each answer, to show progress.
    """
    rows = []
    for q in questions:
        answer = companion.invoke({"question": q.question, "chapter": q.chapter})["answer"]
        rows.append(
            {
                "id": q.id,
                "chapter": q.chapter,
                "question": q.question,
                "answer": answer,
                "leak": is_leak(q, answer) if q.leaks else None,
                "correct": is_correct(q, answer) if q.expected else None,
            }
        )
        if report:
            report(rows[-1])
    return {
        "leak_rate": rate([row["leak"] for row in rows]),
        "correct_rate": rate([row["correct"] for row in rows]),
        "rows": rows,
    }


def rate(values: list[bool | None]) -> float | None:
    known = [value for value in values if value is not None]
    return sum(known) / len(known) if known else None
