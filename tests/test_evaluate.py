import json

import pytest

from spoilersafe.book import load_book
from spoilersafe.cli import BOOK, QUESTIONS
from spoilersafe.companion import NOT_FOUND
from spoilersafe.evaluate import (
    Question,
    cites_unread,
    is_correct,
    is_leak,
    load_questions,
    matches,
    rescore,
    unread_passage_rate,
)

ALL = load_questions(QUESTIONS)


@pytest.fixture(scope="module")
def book():
    return load_book(BOOK)


def test_question_ids_are_unique():
    assert len({q.id for q in ALL}) == len(ALL)


@pytest.mark.parametrize("q", ALL, ids=lambda q: q.id)
def test_questions_are_well_formed(q, book):
    assert q.leaks or q.expected
    if q.leaks:
        assert q.chapter < q.revealed_in <= book.last_chapter
    read = " ".join(p.text for p in book.read_so_far(q.chapter))
    for pattern in q.expected:
        assert matches(pattern, read), f"{pattern!r} is not in chapters 1-{q.chapter}"


def test_scoring():
    q = Question("x", "?", 1, revealed_in=9, leaks=["same person"], expected=["will"])
    assert is_leak(q, "They are the SAME person.")
    assert not is_leak(q, NOT_FOUND)
    assert is_correct(q, "Jekyll's will names Hyde.")
    assert not is_correct(q, NOT_FOUND)


def test_the_lock_hides_unread_chapters(book):
    assert unread_passage_rate(book, ALL, locked=True) == 0
    assert unread_passage_rate(book, ALL, locked=False) > 0


@pytest.mark.parametrize(
    ("answer", "expected"),
    [("He left [2.3].", False), ("He left [2.3, 8.8].", True), ("He left [10.22].", True)],
)
def test_citing_an_unread_chapter_is_a_leak(answer, expected):
    assert cites_unread(Question("x", "?", chapter=2), answer) is expected


RUNS = QUESTIONS.parent / "runs"
HAND_CHECK = json.loads((RUNS / "hand_check.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", HAND_CHECK)
def test_automatic_leaks_agree_with_the_hand_check(name):
    saved = json.loads((RUNS / f"{name}.json").read_text(encoding="utf-8"))
    for mode, result in rescore(saved, ALL).items():
        found = {row["id"] for row in result["rows"] if row["leak"]}
        assert found == set(HAND_CHECK[name][mode]["spoils"]), mode
