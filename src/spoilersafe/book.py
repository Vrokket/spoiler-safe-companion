"""Load a book and cut it into passages that remember which chapter they come from."""

import re
from dataclasses import dataclass
from pathlib import Path

from .epub import read_epub

CHAPTER_HEADING = re.compile(r"^## (\d+)\. (.+)$", re.M)
SENTENCE_BREAK = re.compile(
    r"(?<!\bMr\.)(?<!\bDr\.)(?<!\bMrs\.)"  # not after "Mr." and friends
    r"""(?<=[.!?”"»…])\s+(?=[A-ZÀ-Ý“"«—])"""
)


@dataclass(frozen=True)
class Passage:
    id: str
    chapter: int
    text: str


@dataclass(frozen=True)
class Book:
    title: str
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
    """Open an EPUB, a folder of EPUBs (the volumes of a series), or a text file of this project."""
    path = Path(path)
    if path.is_dir():
        title, chapters = read_series(path)
    elif path.suffix.lower() == ".epub":
        title, sections = read_epub(path)
        chapters = [(section.title, "\n\n".join(section.paragraphs)) for section in sections]
    else:
        title, chapters = read_text(path)
    refuse_unspaced(chapters)
    titles = {number: name for number, (name, _) in enumerate(chapters, start=1)}
    passages = [
        Passage(id=f"{number}.{index}", chapter=number, text=text)
        for number, (_, body) in enumerate(chapters, start=1)
        for index, text in enumerate(split_passages(body, max_words), start=1)
    ]
    return Book(title, titles, passages)


def read_series(folder: Path) -> tuple[str, list[tuple[str, str]]]:
    """Read every EPUB of the folder as one long book. "Volume 10" comes after "Volume 9"."""
    volumes = sorted(folder.glob("*.epub"), key=lambda file: natural_order(file.stem))
    if not volumes:
        raise ValueError(f"no .epub file in {folder}")
    chapters = []
    for number, volume in enumerate(volumes, start=1):
        _, sections = read_epub(volume)
        chapters += [(f"Vol. {number}: {s.title}", "\n\n".join(s.paragraphs)) for s in sections]
    return folder.name, chapters


def natural_order(name: str) -> list[tuple[int, int, str]]:
    parts = re.findall(r"\d+|\D+", name.lower())
    return [(0, int(part), "") if part.isdecimal() else (1, 0, part) for part in parts]


def read_text(path: Path) -> tuple[str, list[tuple[str, str]]]:
    # split() gives [before, number, title, body, number, title, body, ...]
    pieces = CHAPTER_HEADING.split(path.read_text(encoding="utf-8"))
    chapters = list(zip(pieces[2::3], pieces[3::3], strict=True))
    if not chapters:
        raise ValueError(f"no '## <number>. <title>' chapter found in {path}")
    return pieces[0].strip().removeprefix("# ") or path.stem, chapters


def refuse_unspaced(chapters: list[tuple[str, str]]) -> None:
    """The search works on words, and Japanese or Chinese text has no spaces to find them."""
    text = "".join(body for _, body in chapters)
    if len(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", text)) > len(text) / 5:
        raise ValueError("books in Japanese or Chinese are not supported yet")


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
        parts = SENTENCE_BREAK.split(text)
        sentences.extend(part for part in parts if part)
    return sentences
