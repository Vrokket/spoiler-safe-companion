# Saved runs

| File | Model | Date |
|---|---|---|
| `gemma4-26b.json` | `gemma4:26b` with Ollama | 24 December 2026 |
| `qwen3.5-9b.json` | `qwen3.5:9b` with Ollama | 24 December 2026 |

Both ran at temperature 0, without a reasoning step, on an RTX 5070 with 32 GB of RAM. The scores
inside these files come from the first version of the scoring. `spoilersafe score <file>` applies
the current one.

`hand_check.json` lists, for each model and mode, the questions whose answer spoils and those whose
answer is correct, after comparing each answer with the book. An answer spoils if it gives away
anything from a chapter the reader has not reached, not only the main twist.
