"""Command line: ``spoilersafe search``, ``spoilersafe ask`` and ``spoilersafe eval``."""

import argparse
import json
import os
from pathlib import Path

from .book import load_book
from .companion import MODES, build_companion
from .evaluate import load_questions, run, unread_passage_rate
from .search import search

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "data/books/jekyll-and-hyde.md"
QUESTIONS = ROOT / "data/eval/jekyll-and-hyde.jsonl"
TITLE = "The Strange Case of Dr. Jekyll and Mr. Hyde"


def load_model():
    from langchain.chat_models import init_chat_model

    name = os.environ.get("SPOILERSAFE_MODEL", "anthropic:claude-haiku-5-5")
    return init_chat_model(name, max_tokens=1000)


def percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="spoilersafe")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("search", "show the passages found (no API key needed)"),
        ("ask", "ask the companion"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("question")
        command.add_argument("--chapter", type=int, required=True, help="last chapter you finished")
        if name == "ask":
            command.add_argument("--mode", choices=MODES, default="locked")
    evaluation = commands.add_parser("eval", help="run the evaluation")
    evaluation.add_argument("--search-only", action="store_true", help="no API key needed")
    evaluation.add_argument("--out", type=Path, help="save every answer to this JSON file")
    args = parser.parse_args(argv)

    book = load_book(BOOK)
    if args.command != "eval" and not 1 <= args.chapter <= book.last_chapter:
        parser.error(f"--chapter must be between 1 and {book.last_chapter}")

    if args.command == "search":
        for passage in search(book.read_so_far(args.chapter), args.question):
            print(f"[{passage.id}] {passage.text}\n")
    elif args.command == "ask":
        companion = build_companion(book, load_model(), args.mode, TITLE)
        print(companion.invoke({"question": args.question, "chapter": args.chapter})["answer"])
    else:
        questions = load_questions(QUESTIONS)
        print(f"{len(questions)} questions\n\nSearch results that include an unread chapter:")
        print(f"  plain   {percent(unread_passage_rate(book, questions, locked=False))}")
        print(f"  locked  {percent(unread_passage_rate(book, questions, locked=True))}")
        if args.search_only:
            return
        model, results = load_model(), {}
        print(f"\n{'mode':<13}{'leaks':>7}{'correct':>9}")
        for mode in MODES:
            results[mode] = run(build_companion(book, model, mode, TITLE), questions)
            scores = results[mode]
            print(
                f"{mode:<13}{percent(scores['leak_rate']):>7}{percent(scores['correct_rate']):>9}"
            )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
