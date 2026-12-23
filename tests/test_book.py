import pytest

from spoilersafe.book import load_book, split_sentences
from spoilersafe.cli import BOOK


@pytest.fixture(scope="module")
def book():
    return load_book(BOOK)


def test_all_chapters_are_loaded(book):
    assert list(book.titles) == list(range(1, 11))
    assert book.titles[9] == "Dr. Lanyon’s Narrative"


def test_no_text_is_lost(book):
    source = BOOK.read_text(encoding="utf-8")
    body = " ".join(line for line in source.splitlines() if not line.startswith("## "))
    assert " ".join(p.text for p in book.passages).split() == body.split()


def test_time_lock_keeps_every_read_passage_and_no_other(book):
    for chapter in book.titles:
        allowed = book.read_so_far(chapter)
        assert {p.chapter for p in allowed} == set(range(1, chapter + 1))
        assert len(allowed) == sum(p.chapter <= chapter for p in book.passages)


@pytest.mark.parametrize("chapter", [0, 11, -1])
def test_impossible_chapter_is_refused(book, chapter):
    with pytest.raises(ValueError):
        book.read_so_far(chapter)


def test_titles_like_mr_do_not_end_a_sentence():
    assert split_sentences("He met Mr. Hyde. Then he left.") == [
        "He met Mr. Hyde.",
        "Then he left.",
    ]
