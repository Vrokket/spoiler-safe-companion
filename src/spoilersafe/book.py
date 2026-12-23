"""Load a book and cut it into passages that remember which chapter they come from."""

import re
from dataclasses import dataclass
from pathlib import Path

CHAPTER_HEADING = re.compile(r"^## (\d+)\. (.+)$", re.M)


@dataclass(frozen=True)
class Passage:
    id: str
    chapter: int
    text: str


@dataclass(frozen=True)
class Book:
    titles: dict[int, str]
    passages: list[Passage]

    @property
    def last_chapter(self) -> int:
        return max(self.titles)

    def read_so_far(self, chapter: int) -> list[Passage]:
        """The time lock: every passage up to and including `chapter`, and nothing after."""
        if not 1 <= chapter <= self.last_chapter:
            raise ValueError(f"chapter must be between 1 and {self.last_chapter}, got {chapter}")
        return [passage for passage in self.passages if passage.chapter <= chapter]


def load_book(path: str | Path, max_words: int = 180) -> Book:
    pieces = CHAPTER_HEADING.split(Path(path).read_text(encoding="utf-8"))
    titles: dict[int, str] = {}
    passages: list[Passage] = []
    # split() gives [before, number, title, body, number, title, body, ...]
    for number, title, body in zip(pieces[1::3], pieces[2::3], pieces[3::3], strict=True):
        chapter = int(number)
        titles[chapter] = title
        for index, text in enumerate(split_passages(body, max_words), start=1):
            passages.append(Passage(id=f"{chapter}.{index}", chapter=chapter, text=text))
    if not passages:
        raise ValueError(f"no '## <number>. <title>' chapter found in {path}")
    return Book(titles, passages)


def split_passages(body: str, max_words: int) -> list[str]:
    """Group whole sentences into passages of at most `max_words` words.

    A passage never crosses a chapter, so its chapter number is always exact. A single
    sentence longer than `max_words` is kept whole.
    """
    passages: list[str] = []
    current: list[str] = []
    size = 0
    for sentence in split_sentences(body):
        words = len(sentence.split())
        if current and size + words > max_words:
            passages.append(" ".join(current))
            current, size = [], 0
        current.append(sentence)
        size += words
    if current:
        passages.append(" ".join(current))
    return passages


def split_sentences(body: str) -> list[str]:
    sentences: list[str] = []
    for paragraph in body.split("\n\n"):
        text = " ".join(paragraph.split())
        # Do not cut after "Mr." and friends.
        parts = re.split(r"(?<!\bMr\.)(?<!\bDr\.)(?<!\bMrs\.)(?<=[.!?”])\s+(?=[A-Z“])", text)
        sentences.extend(part for part in parts if part)
    return sentences
