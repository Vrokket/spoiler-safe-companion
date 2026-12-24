import numpy as np
import pytest

from spoilersafe.book import Book, Passage, load_book
from spoilersafe.cli import BOOK
from spoilersafe.search import HybridSearch, merge
from spoilersafe.search import keyword_search as search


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


def test_related_words_are_searched_too():
    book = passages("a quiet street", "his daughter smiled", "a cane by the door")
    assert search(book, "Do they have a child?") == []
    assert [p.id for p in search(book, "Do they have a child?", related="son daughter")] == ["1.2"]


def test_merge_prefers_what_both_rankings_like():
    a, b, c = passages("a", "b", "c")
    assert merge([a, b], [c, b]) == [b, a, c]


def test_merge_keeps_the_best_of_each_ranking():
    everything = passages(*(str(n) for n in range(40)))
    best, others = everything[0], everything[1:]
    assert best in merge([best, *others[:29]], others[:30])[:10]


class ToyEmbeddings:
    """Knows two ideas, family and weather, and counts how often it is asked."""

    ideas = ({"child", "daughter", "son"}, {"rain", "snow", "storm"})

    def __init__(self):
        self.documents = 0

    def embed_query(self, text):
        words = set(text.lower().replace("?", "").replace(".", "").split())
        return [0.01 + len(words & idea) for idea in self.ideas]

    def embed_documents(self, texts):
        self.documents += len(texts)
        return [self.embed_query(text) for text in texts]


def family_book():
    texts = ["The storm grew.", "His daughter smiled.", "The snow fell.", "A son was born."]
    chapters = enumerate(texts, start=1)
    return Book(
        "Test",
        {n: str(n) for n in range(1, 5)},
        [Passage(id=f"{n}.1", chapter=n, text=text) for n, text in chapters],
    )


def test_hybrid_search_finds_the_same_idea_in_other_words():
    book = family_book()
    assert search(book.passages, "Is there a child?") == []
    found = HybridSearch(book, ToyEmbeddings(), "toy")(book.passages, "Is there a child?", k=2)
    assert {p.id for p in found} == {"2.1", "4.1"}


def test_hybrid_search_respects_the_time_lock():
    book = family_book()
    hybrid = HybridSearch(book, ToyEmbeddings(), "toy")
    for chapter in book.titles:
        found = hybrid(book.read_so_far(chapter), "Is there a child?", related="son daughter")
        assert found and all(p.chapter <= chapter for p in found)
    assert hybrid([], "Is there a child?") == []


def test_book_is_embedded_once_per_model(tmp_path):
    book, toy = family_book(), ToyEmbeddings()
    first = HybridSearch(book, toy, "toy", tmp_path)
    again = HybridSearch(book, toy, "toy", tmp_path)
    assert toy.documents == 4
    assert np.allclose(first.vectors["2.1"], again.vectors["2.1"])
    HybridSearch(book, toy, "another model", tmp_path)
    assert toy.documents == 8


@pytest.mark.parametrize("chapter", [1, 5, 9])
def test_related_words_cannot_unlock_a_chapter(chapter):
    found = search(load_book(BOOK).read_so_far(chapter), "Who is Hyde?", related="jekyll potion")
    assert found and all(p.chapter <= chapter for p in found)
