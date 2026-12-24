"""Find the passages that help to answer a question, among those the reader is allowed to see.

Two searches complete each other:

- by words (BM25): exact, so it is good with names, but "killed" does not find "murder"
- by meaning (embeddings): "killed" finds "murder", but it can confuse two characters

``HybridSearch`` merges the two rankings. A search also accepts ``related`` words, which the
companion asks the model for, and adds them to the search by words.
"""

import hashlib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np
from langchain_core.embeddings import Embeddings

from .book import Book, Passage


class Search(Protocol):
    def __call__(
        self, passages: list[Passage], query: str, k: int = 10, related: str = ""
    ) -> list[Passage]: ...


# Reciprocal rank fusion usually uses 60, for long lists. Here that let passages in the middle of
# both rankings push out the best one of a single ranking, so the top places weigh more.
RRF_K = 5
CANDIDATES = 30  # how many passages each search proposes before merging
BATCH = 64

STOP_WORDS = frozenset(
    "a an and are as at be been but by did do does for from had has have he her his how i in is "
    "it its me my not of on or she so that the their them they this to was were what when where "
    "which who whom why will with would you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case words without accents, so that "Elea" finds "Éléa" in a French book."""
    plain = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    plain = "".join(char for char in plain if not unicodedata.combining(char))
    words = re.findall(r"[^\W_]+", re.sub(r"'s\b", "", plain))
    return [word for word in words if word not in STOP_WORDS]


def keyword_search(
    passages: list[Passage], query: str, k: int = 10, related: str = ""
) -> list[Passage]:
    """Return the `k` best passages for `query`, best first.

    The word statistics are computed on `passages` only. The caller passes the chapters
    already read, so unread chapters cannot influence the ranking either.
    """
    k1, b = 1.5, 0.75  # usual BM25 settings: word repetition, passage length
    counts = [Counter(tokenize(passage.text)) for passage in passages]
    lengths = [sum(count.values()) for count in counts]
    average = sum(lengths) / len(lengths) if lengths else 0.0
    found_in = Counter(word for count in counts for word in count)

    wanted = set(tokenize(f"{query} {related}"))
    scored: list[tuple[float, int]] = []
    for index, count in enumerate(counts):
        score = 0.0
        for word in wanted:
            if word not in count:
                continue
            rarity = math.log(1 + (len(counts) - found_in[word] + 0.5) / (found_in[word] + 0.5))
            length = 1 - b + b * lengths[index] / average
            score += rarity * count[word] * (k1 + 1) / (count[word] + k1 * length)
        if score > 0:
            scored.append((score, index))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [passages[index] for _, index in scored[:k]]


class HybridSearch:
    """Search by words and by meaning, then merge.

    The whole book is embedded once and saved, because that is the slow part. This does not break
    the time lock: each search only looks at the vectors of the passages it is given.
    """

    def __init__(
        self,
        book: Book,
        embeddings: Embeddings,
        name: str,
        cache: Path | None = None,
        report: Callable[[int, int], None] | None = None,
    ) -> None:
        self.embeddings = embeddings
        texts = [passage.text for passage in book.passages]
        key = hashlib.sha256("\n".join([name, *texts]).encode()).hexdigest()[:24]
        saved = cache / f"{key}.npy" if cache else None
        if saved and saved.exists():
            vectors = np.load(saved)
        else:
            vectors = self.embed(texts, report)
            if saved:
                saved.parent.mkdir(parents=True, exist_ok=True)
                np.save(saved, vectors)
        self.vectors = {p.id: v for p, v in zip(book.passages, vectors, strict=True)}

    def embed(self, texts: list[str], report: Callable[[int, int], None] | None) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), BATCH):
            rows += self.embeddings.embed_documents(texts[start : start + BATCH])
            if report:
                report(len(rows), len(texts))
        return normalize(np.array(rows, dtype=np.float32))

    def __call__(
        self, passages: list[Passage], query: str, k: int = 10, related: str = ""
    ) -> list[Passage]:
        by_words = keyword_search(passages, query, CANDIDATES, related)
        by_meaning = self.search_meaning(passages, query, CANDIDATES)
        return merge(by_words, by_meaning)[:k]

    def search_meaning(self, passages: list[Passage], query: str, k: int) -> list[Passage]:
        if not passages:
            return []
        question = normalize(np.array(self.embeddings.embed_query(query), dtype=np.float32))
        # With vectors of length 1, this product is the cosine similarity.
        similarity = np.stack([self.vectors[p.id] for p in passages]) @ question
        return [passages[index] for index in np.argsort(-similarity, kind="stable")[:k]]


def normalize(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def merge(*rankings: list[Passage]) -> list[Passage]:
    """Reciprocal rank fusion: being near the top of several rankings beats topping one."""
    scores: Counter[Passage] = Counter()
    for ranking in rankings:
        for rank, passage in enumerate(ranking, start=1):
            scores[passage] += 1 / (RRF_K + rank)
    return [passage for passage, _ in scores.most_common()]
