"""Turn a Standard Ebooks source folder into one plain text file.

Usage: python scripts/convert_standard_ebook.py path/to/ebook-repo data/books/my-book.md
"""

import html
import re
import sys
from pathlib import Path


def clean(fragment: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", fragment))
    text = text.replace("\u2060", "").replace("\ufeff", "").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def convert(ebook: Path) -> str:
    def number(path: Path) -> int:
        return int(re.search(r"\d+", path.stem).group())

    parts = []
    for path in sorted((ebook / "src/epub/text").glob("chapter-*.xhtml"), key=number):
        source = path.read_text(encoding="utf-8")
        title = clean(re.search(r"<h2[^>]*>(.*?)</h2>", source, re.S).group(1))
        paragraphs = [clean(p) for p in re.findall(r"<p[^>]*>(.*?)</p>", source, re.S)]
        parts.append(f"## {number(path)}. {title}\n\n" + "\n\n".join(p for p in paragraphs if p))
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(convert(Path(sys.argv[1])), encoding="utf-8")
