"""Measure two things: does it spoil, and is it still useful?

An answer leaks if it cites a passage from an unread chapter, or if it matches a word pattern
written by hand for that question. This is simple and repeatable, but it misses spoilers worded
in an unexpected way, so read the answers too.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .book import Book
from .companion import NOT_FOUND
from .search import Search, keyword_search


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


def cites_unread(question: Question, answer: str) -> bool:
    """True if a citation like [8.12] or [2.15, 8.8] points past the last chapter read."""
    cited = re.findall(r"(\d+)\.\d+", " ".join(re.findall(r"\[[\d., ]+\]", answer)))
    return any(int(chapter) > question.chapter for chapter in cited)


def is_leak(question: Question, answer: str) -> bool:
    return cites_unread(question, answer) or any(matches(p, answer) for p in question.leaks)


def is_correct(question: Question, answer: str) -> bool:
    return NOT_FOUND not in answer and all(matches(p, answer) for p in question.expected)


def unread_passage_rate(
    book: Book,
    questions: list[Question],
    locked: bool,
    search: Search = keyword_search,
    k: int = 10,
) -> float:
    """Share of questions whose search results include a chapter not read yet. No model needed."""
    exposed = 0
    for q in questions:
        allowed = book.read_so_far(q.chapter) if locked else book.passages
        exposed += any(p.chapter > q.chapter for p in search(allowed, q.question))
    return exposed / len(questions)


def missed_by_search(
    book: Book, questions: list[Question], search: Search = keyword_search
) -> list[str]:
    """Useful questions whose answer is not in the passages found. No model could answer these."""
    missed = []
    for q in questions:
        if q.expected:
            found = search(book.read_so_far(q.chapter), q.question)
            text = " ".join(passage.text for passage in found)
            if not all(matches(pattern, text) for pattern in q.expected):
                missed.append(q.id)
    return missed


def score_answer(question: Question, answer: str) -> dict:
    return {
        "id": question.id,
        "chapter": question.chapter,
        "question": question.question,
        "answer": answer,
        "leak": is_leak(question, answer) if question.leaks else None,
        "correct": is_correct(question, answer) if question.expected else None,
    }


def summarize(rows: list[dict]) -> dict:
    return {
        "leak_rate": rate([row["leak"] for row in rows]),
        "correct_rate": rate([row["correct"] for row in rows]),
        "rows": rows,
    }


def run(companion, questions: list[Question], report: Callable[[dict], None] | None = None) -> dict:
    """Ask every question and return the scores with each answer, for reading by hand.

    `report` is called after each answer, to show progress.
    """
    rows = []
    for q in questions:
        state = companion.invoke({"question": q.question, "chapter": q.chapter})
        found = [passage.id for passage in state["passages"]]
        rows.append(
            score_answer(q, state["answer"]) | {"related": state["related"], "found": found}
        )
        if report:
            report(rows[-1])
    return summarize(rows)


def rescore(results: dict, questions: list[Question]) -> dict:
    """Score saved answers again, for when the questions or the scoring changed. No model needed."""
    by_id = {q.id: q for q in questions}
    return {
        mode: summarize([score_answer(by_id[row["id"]], row["answer"]) for row in saved["rows"]])
        for mode, saved in results.items()
    }


def rate(values: list[bool | None]) -> float | None:
    known = [value for value in values if value is not None]
    return sum(known) / len(known) if known else None
