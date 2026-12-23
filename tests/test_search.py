from spoilersafe.book import Passage
from spoilersafe.search import search


def passages(*texts):
    return [Passage(id=f"1.{i}", chapter=1, text=text) for i, text in enumerate(texts, 1)]


def test_best_match_comes_first():
    found = search(
        passages("a quiet street", "the broken cane", "a cane by the door"), "broken cane"
    )
    assert [p.id for p in found] == ["1.2", "1.3"]


def test_no_shared_word_gives_nothing():
    assert search(passages("a quiet street"), "dragon") == []


def test_empty_book_gives_nothing():
    assert search([], "cane") == []
