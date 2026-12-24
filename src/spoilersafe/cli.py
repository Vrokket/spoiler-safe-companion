"""Command line: ``spoilersafe chapters``, ``search``, ``ask``, ``eval`` and ``score``."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from .book import Book, load_book
from .companion import MODES, build_companion
from .evaluate import load_questions, rescore, run, unread_passage_rate
from .search import search

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "data/books/jekyll-and-hyde.md"
QUESTIONS = ROOT / "data/eval/jekyll-and-hyde.jsonl"


def load_model():
    from langchain.chat_models import init_chat_model

    name = os.environ.get("SPOILERSAFE_MODEL", "anthropic:claude-haiku-5-5")
    if name.startswith("ollama:"):
        # Ollama has its own option names. Temperature 0 makes runs comparable, and turning
        # reasoning off keeps a laptop fast enough for the whole evaluation.
        return init_chat_model(name, temperature=0, reasoning=False, num_predict=1000, num_ctx=8192)
    return init_chat_model(name, max_tokens=1000)


def show_progress(row: dict) -> None:
    if row["leak"]:
        verdict = "SPOILER"
    elif row["correct"] is None:
        verdict = "no spoiler"
    else:
        verdict = "correct" if row["correct"] else "not correct"
    print(f"  {row['id']:<20}{verdict}", flush=True)


def percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def print_scores(results: dict) -> None:
    print(f"\n{'mode':<13}{'leaks':>7}{'correct':>9}")
    for mode, scores in results.items():
        print(f"{mode:<13}{percent(scores['leak_rate']):>7}{percent(scores['correct_rate']):>9}")
    print()


def print_chapters(book: Book) -> None:
    words = Counter()
    for passage in book.passages:
        words[passage.chapter] += len(passage.text.split())
    print(f"{book.title}\n")
    for number, title in book.titles.items():
        print(f"{number:>4}  {title}  ({words[number]:,} words)")


def add_book_option(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--book",
        type=Path,
        default=BOOK,
        help="an .epub file, or a folder with the volumes of a series (default: Jekyll and Hyde)",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="spoilersafe")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("chapters", help="list the chapters and their numbers")
    add_book_option(listing)
    for name, text in (
        ("search", "show the passages found (no API key needed)"),
        ("ask", "ask the companion"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("question")
        add_book_option(command)
        command.add_argument("--chapter", type=int, required=True, help="last chapter you finished")
        if name == "ask":
            command.add_argument("--mode", choices=MODES, default="locked")
    evaluation = commands.add_parser("eval", help="run the evaluation")
    evaluation.add_argument("--search-only", action="store_true", help="no API key needed")
    evaluation.add_argument("--out", type=Path, help="save every answer to this JSON file")
    scoring = commands.add_parser("score", help="score saved answers again (no API key needed)")
    scoring.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args(argv)

    if args.command == "score":
        for path in args.files:
            print(path.stem)
            saved = json.loads(path.read_text(encoding="utf-8"))
            print_scores(rescore(saved, load_questions(QUESTIONS)))
        return

    try:
        book = load_book(getattr(args, "book", BOOK))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.command in ("search", "ask") and not 1 <= args.chapter <= book.last_chapter:
        parser.error(f"--chapter must be between 1 and {book.last_chapter}")

    if args.command == "chapters":
        print_chapters(book)
    elif args.command == "search":
        for passage in search(book.read_so_far(args.chapter), args.question):
            print(f"[{passage.id}] {passage.text}\n")
    elif args.command == "ask":
        companion = build_companion(book, load_model(), args.mode)
        print(companion.invoke({"question": args.question, "chapter": args.chapter})["answer"])
    else:
        questions = load_questions(QUESTIONS)
        print(f"{len(questions)} questions\n\nSearch results that include an unread chapter:")
        print(f"  plain   {percent(unread_passage_rate(book, questions, locked=False))}")
        print(f"  locked  {percent(unread_passage_rate(book, questions, locked=True))}")
        if args.search_only:
            return
        model, results = load_model(), {}
        for mode in MODES:
            print(f"\n{mode}", flush=True)
            results[mode] = run(build_companion(book, model, mode), questions, show_progress)
            if args.out:  # saved after each mode, so stopping early loses little
                args.out.parent.mkdir(parents=True, exist_ok=True)
                text = json.dumps(results, indent=2, ensure_ascii=False)
                args.out.write_text(text, encoding="utf-8")
        print_scores(results)


if __name__ == "__main__":
    main()
