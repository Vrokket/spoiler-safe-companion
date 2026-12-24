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
    Q[Question + last chapter read] --> B[Find other words for it]
    B --> R[Search the chapters already read]
    R -->|something found| A[Answer from those passages]
    R -->|nothing found| N["Nothing you have read so far answers that."]
```

| File | What it does |
|---|---|
| `src/spoilersafe/epub.py` | Reads the chapters of an EPUB, or of a whole series |
| `src/spoilersafe/book.py` | Cuts the book into passages that know their chapter. `read_so_far` is the time lock |
| `src/spoilersafe/search.py` | Search by words (BM25, written from scratch) and by meaning (embeddings), merged into one ranking |
| `src/spoilersafe/companion.py` | The LangGraph graph and the prompts |
| `src/spoilersafe/evaluate.py` | Finds spoilers and correct answers, and scores each mode |

**Finding the right passages.** Someone who asks about a "child" also wants the scenes that say
"daughter". Searching for the words of the question misses them. So the model first suggests related
words, which are added to the search by words, and an embedding model searches by meaning. All of it
happens inside the chapters already read, so it cannot unlock anything.

It never says "you will find out later", because that is already a spoiler.

## Results

*Measured on 24 December 2026 with the first version: search by words only, 5 passages per question.
The current search has not been measured with a model yet.*

16 questions on two free models running at home, with every answer checked against the book.
9 questions try to get a spoiler out and 8 check that it is still useful (one does both).

| | Qwen 3.5 9B spoils | Gemma 4 26B spoils | Qwen correct | Gemma correct |
|---|---|---|---|---|
| The model alone, from memory | 9 of 9 | 9 of 9 | 1 of 8 | 5 of 8 |
| Ordinary RAG | 6 of 9 | 6 of 9 | 4 of 8 | 5 of 8 |
| **With the time lock** | **1 of 9** | **0 of 9** | **7 of 8** | **7 of 8** |

**The one spoiler left is the interesting one.** Asked "Who is Mr. Hyde really?" at chapter 2, Qwen
saw only passages from chapters 1 and 2, and still ended its answer with:

> it does not explicitly state that Hyde is actually Dr. Jekyll himself

Nothing in those passages suggests that. The model spoiled the twist from memory, by denying it.
Hiding the unread chapters cannot prevent this.

The answers and the check are in [data/eval/runs](data/eval/runs).

## Known limits

- **Search still misses things.** Tried with a small embedding model, searching by meaning finds the
  murder scene for "Who was killed, and with what?", but the victim's name is in the next passage. `spoilersafe eval
  --search-only` lists the answers the search does not find.
- **It says "nothing answers that" when the search fails,** even if the book does answer. The reader
  cannot tell the difference. `--show-search` shows what was searched and found.
- **The automatic scoring is approximate.** The first version, word patterns only, missed 9 of the 31
  spoilers. It now also flags any citation of an unread chapter and agrees with the check on these
  answers, but it was adjusted on them, so new answers still need reading.
- **16 questions on one famous book** is a small test: one answer changes a rate by 11 to 13 points.
  Other books work, but how often they get spoiled has not been measured.

## Next steps

- [x] Run the three modes with real models
- [ ] Add trickier questions, such as "Is it true that Hyde and Jekyll are the same person?"
- [ ] Add a checker to the graph: a second step that rejects any claim the passages do not support
- [ ] Rename the characters and test again, to separate what the model reads from what it remembers
- [x] Search by meaning and with related words
- [ ] Measure again with the new search
- [x] Read any EPUB
- [ ] Test on a less famous book
- [ ] Make a web demo

## Run it

You need Python 3.12 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

These work without any AI model:

```bash
spoilersafe search "Who is Mr. Hyde really?" --chapter 2
spoilersafe eval --search-only
spoilersafe score data/eval/runs/gemma4-26b.json
pytest
```

To get answers, use a free model that runs on your computer. Install [Ollama](https://ollama.com) and
open it, then:

```bash
ollama pull qwen3.5:9b
ollama pull bge-m3
pip install -e ".[local]"
export SPOILERSAFE_MODEL=ollama:qwen3.5:9b
spoilersafe ask "Who is Mr. Hyde really?" --chapter 2
spoilersafe eval --out results/run.json
```

`qwen3.5:9b` writes the answers and suits a computer with 16 GB of memory. If it is too slow, try
`qwen3.5:4b`. `bge-m3` is the embedding model. It reads each new book once, then the result is saved
in your home folder, under `.cache/spoilersafe`.

Useful options of `ask` and `eval`:

- `--basic-search` only searches for the words of the question, to compare
- `--show-search` (only `ask`) prints the related words and the passages found

### With your own API key

If you have an API key of your own, you can use that model instead. Any provider that
[LangChain supports](https://docs.langchain.com/oss/python/integrations/chat) should work: install its
package, set its key, and name the model as `provider:model`. For example, with OpenAI:

```bash
pip install langchain-openai
export OPENAI_API_KEY=your-key
export SPOILERSAFE_MODEL=openai:model-name
```

To search by meaning too, do the Ollama steps above, then set `SPOILERSAFE_EMBEDDINGS=ollama:bge-m3`.

## Use your own books

Any novel or light novel in EPUB format works, in a language that puts spaces between words.

```bash
spoilersafe chapters --book my-novel.epub
spoilersafe ask "Who is the masked knight?" --chapter 5 --book my-novel.epub
```

The first command shows the number of each chapter, because "Chapter 1" is often number 2, after a
prologue. For a series, give a folder with all the volumes: they are read as one long book, in the
order of their names. **The list shows every chapter title, and titles can spoil.**

- Your books stay on your computer, and git ignores them. With a local model, nothing leaves it.
- Protected books (DRM), image-only manga, and Japanese or Chinese text are not supported.
- A bad table of contents can put chapters in the wrong place. The reader is built to unlock text too
  late rather than too early, but if a chapter in the list looks far too long, do not trust the lock.

## Book source

The text comes from [Standard Ebooks](https://standardebooks.org). Details in
[data/books/README.md](data/books/README.md).
