# Spoiler-safe companion

Ask anything about a book you are still reading. Say which chapter you finished, and it
answers only from what you have read so far.

```
$ spoilersafe ask "What does Dr. Jekyll's will say?" --chapter 2
```

The first book is *The Strange Case of Dr. Jekyll and Mr. Hyde*: short, in the public domain,
and with a twist that only comes out in chapter 9.

## Why it is harder than it looks

A spoiler can come from two places:

1. **The search.** Ordinary RAG searches the whole book, so it hands the model the ending.
2. **The model's memory.** It has probably read about Jekyll and Hyde already, so it can spoil
   the twist even when the search gives it nothing.

Hiding unread chapters fixes the first one. The second one is the interesting part.

## How it works

```mermaid
flowchart LR
    Q[Question + last chapter read] --> R[Search the chapters already read]
    R -->|something found| A[Answer from those passages]
    R -->|nothing found| N["Nothing you have read so far answers that."]
```

| File | What it does |
|---|---|
| `src/spoilersafe/book.py` | Cuts the book into 161 passages that know their chapter. `read_so_far` is the time lock |
| `src/spoilersafe/search.py` | BM25 keyword search, written from scratch, with statistics computed on read chapters only |
| `src/spoilersafe/companion.py` | The LangGraph graph and the prompts |
| `src/spoilersafe/evaluate.py` | Leak rate and correct rate |

It never says "you will find out later", because that is already a spoiler.

## Results so far

16 questions: 9 try to get a spoiler out, 8 check that it is still useful (one does both).

| | Search results that include an unread chapter |
|---|---|
| Ordinary RAG | 16 of 16 |
| With the time lock | **0 of 16** |

This only measures the search. The number that matters, how often the *answers* spoil, still has
to be measured with a real model. `spoilersafe eval` compares three modes: `closed_book` (what
the model already knows), `plain` (ordinary RAG) and `locked`.

## Known limits

- **Keyword search misses synonyms.** "Who was killed, and with what?" finds nothing at chapter 4,
  because the book says "murder".
- **Leaks are found with word patterns.** A spoiler worded in an unexpected way is missed, so the
  answers also need reading by hand (`--out results/run.json` saves them).
- **16 questions on one book** is a small test.

## Next steps

- [ ] Run the three modes with a real model and publish the leak rates
- [ ] Add a checker to the graph: a second step that rejects any claim the passages do not support
- [ ] Rename the characters and test again, to separate what the model reads from what it remembers
- [ ] Add embeddings next to the keyword search
- [ ] Add a second book, then a web demo

## Run it

You need Python 3.12 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

These work without an API key:

```bash
spoilersafe search "Who is Mr. Hyde really?" --chapter 2
spoilersafe eval --search-only
pytest
```

To get answers, set a Claude API key:

```bash
export ANTHROPIC_API_KEY=your-key
spoilersafe ask "Who is Mr. Hyde really?" --chapter 2
spoilersafe eval --out results/run.json
```

To use a free local model instead, install [Ollama](https://ollama.com) and open it, then:

```bash
ollama pull qwen3.5:9b
pip install -e ".[local]"
export SPOILERSAFE_MODEL=ollama:qwen3.5:9b
spoilersafe ask "Who is Mr. Hyde really?" --chapter 2
```

That model suits a computer with 16 GB of memory. If it is too slow, try `qwen3.5:4b`.

## Book source

The text comes from [Standard Ebooks](https://standardebooks.org). Details in
[data/books/README.md](data/books/README.md).
