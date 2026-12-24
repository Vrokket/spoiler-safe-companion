"""Command line: ``spoilersafe chapters``, ``search``, ``ask``, ``eval`` and ``score``."""

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from .book import Book, load_book
from .companion import MODES, build_companion
from .evaluate import load_questions, missed_by_search, rescore, run, unread_passage_rate
from .search import HybridSearch, Search, keyword_search

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path.home() / ".cache" / "spoilersafe"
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


def load_search(book: Book, basic: bool) -> Search:
    """Add the search by meaning when there is an embedding model for it.

    With a local model, Ollama is there anyway, so it is used by default.
    """
    local = os.environ.get("SPOILERSAFE_MODEL", "").startswith("ollama:")
    name = os.environ.get("SPOILERSAFE_EMBEDDINGS", "ollama:bge-m3" if local else "")
    if basic or not name:
        return keyword_search
    from langchain.embeddings import init_embeddings

    def report(done: int, total: int) -> None:
        print(f"\rReading the book: {done}/{total} passages", end="", file=sys.stderr, flush=True)
        if done == total:
            print(file=sys.stderr)

    return HybridSearch(book, init_embeddings(name), name, CACHE, report)


def explain(error: Exception) -> str | None:
    """One clear sentence for the usual problems with Ollama, or None for anything else."""
    text = str(error)
    local = os.environ.get("SPOILERSAFE_MODEL", "").startswith("ollama:")
    # ollama raises ConnectionError or httpx.ConnectError, depending on the call
    if local and (isinstance(error, ConnectionError) or type(error).__name__ == "ConnectError"):
        return "Ollama is not running. Open the Ollama app, then try again."
    if not type(error).__module__.startswith("ollama"):
        return None
    missing = re.search(r"model ['\"]?([\w.:/-]+)['\"]? not found", text)
    if missing:
        return f"The model is not downloaded yet. Run: ollama pull {missing.group(1)}"
    if "terminated" in text or "CUDA" in text:
        return (
            "Ollama crashed while loading the model. This is not caused by your question or your "
            "book. Restart Ollama, or try a smaller model.\n\nOllama said: " + text.strip()[-300:]
        )
    return f"Ollama said: {text}"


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


def add_search_option(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--basic-search",
        action="store_true",
        help="only search for the words of the question, to compare with the full search",
    )


def main(argv: list[str] | None = None) -> None:
    try:
        run_command(argv)
    except Exception as error:
        message = explain(error)
        if message is None:
            raise
        sys.exit(message)


def run_command(argv: list[str] | None) -> None:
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
        add_search_option(command)
        command.add_argument("--chapter", type=int, required=True, help="last chapter you finished")
        if name == "ask":
            command.add_argument("--mode", choices=MODES, default="locked")
            command.add_argument(
                "--show-search", action="store_true", help="also show how the passages were found"
            )
    evaluation = commands.add_parser("eval", help="run the evaluation")
    add_search_option(evaluation)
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
        search = load_search(book, args.basic_search)
        for passage in search(book.read_so_far(args.chapter), args.question):
            print(f"[{passage.id}] {passage.text}\n")
    elif args.command == "ask":
        search = load_search(book, args.basic_search or args.mode == "closed_book")
        broaden = not args.basic_search
        companion = build_companion(book, load_model(), args.mode, search, broaden)
        state = companion.invoke({"question": args.question, "chapter": args.chapter})
        if args.show_search:
            print(f"Also searched: {state['related'] or '-'}")
            print(f"Passages: {', '.join(p.id for p in state['passages']) or '-'}\n")
        print(state["answer"])
    else:
        questions = load_questions(QUESTIONS)
        search = load_search(book, args.basic_search)
        print(f"{len(questions)} questions\n\nSearch results that include an unread chapter:")
        for name, locked in (("plain", False), ("locked", True)):
            print(f"  {name:<8}{percent(unread_passage_rate(book, questions, locked, search))}")
        missed = missed_by_search(book, questions, search)
        print(f"\nAnswers the search did not find: {', '.join(missed) or 'none'}")
        if args.search_only:
            return
        model, results = load_model(), {}
        for mode in MODES:
            print(f"\n{mode}", flush=True)
            companion = build_companion(book, model, mode, search, broaden=not args.basic_search)
            results[mode] = run(companion, questions, show_progress)
            if args.out:  # saved after each mode, so stopping early loses little
                args.out.parent.mkdir(parents=True, exist_ok=True)
                text = json.dumps(results, indent=2, ensure_ascii=False)
                args.out.write_text(text, encoding="utf-8")
        print_scores(results)


if __name__ == "__main__":
    main()
