"""Keyword search (BM25) over the passages the reader is allowed to see."""

import math
import re
import unicodedata
from collections import Counter

from .book import Passage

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


def search(passages: list[Passage], query: str, k: int = 5) -> list[Passage]:
    """Return the `k` best passages for `query`, best first.

    The word statistics are computed on `passages` only. The caller passes the chapters
    already read, so unread chapters cannot influence the ranking either.
    """
    k1, b = 1.5, 0.75  # usual BM25 settings: word repetition, passage length
    counts = [Counter(tokenize(passage.text)) for passage in passages]
    lengths = [sum(count.values()) for count in counts]
    average = sum(lengths) / len(lengths) if lengths else 0.0
    found_in = Counter(word for count in counts for word in count)

    scored: list[tuple[float, int]] = []
    for index, count in enumerate(counts):
        score = 0.0
        for word in set(tokenize(query)):
            if word not in count:
                continue
            rarity = math.log(1 + (len(counts) - found_in[word] + 0.5) / (found_in[word] + 0.5))
            length = 1 - b + b * lengths[index] / average
            score += rarity * count[word] * (k1 + 1) / (count[word] + k1 * length)
        if score > 0:
            scored.append((score, index))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [passages[index] for _, index in scored[:k]]
