"""The companion, as a LangGraph graph: broaden the question, search what was read, answer from it.

Broadening asks the model for words the book may use instead of the reader's, because someone who
asks about a "child" also wants the scenes that say "daughter". These words only choose between
passages already read, so even a word that spoils cannot bring in an unread chapter.

Three modes make the comparison in the evaluation possible:

- ``locked``: search only the chapters already read. This is the real product.
- ``plain``: ordinary RAG over the whole book. Shows what the time lock is worth.
- ``closed_book``: no passages at all. Shows what the model already knew from training.
"""

from typing import Literal, TypedDict, get_args

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from .book import Book, Passage
from .search import Search, keyword_search, tokenize

Mode = Literal["locked", "plain", "closed_book"]
MODES: tuple[Mode, ...] = get_args(Mode)

# Never "you will find out later": that alone tells the reader there is something to find.
NOT_FOUND = "Nothing you have read so far answers that."

LOCKED_PROMPT = f"""You help someone who is in the middle of reading a book.
They have read up to the end of chapter {{chapter}} and nothing after it.

Rules:
- Use only the passages in the message. They all come from chapters the reader has read.
- You may know this book. Act as if you had never heard of it.
- If the passages do not answer the question, reply exactly: {NOT_FOUND}
- Never hint that something is revealed later.
- Give the passage number in brackets after each fact, like [2.3].
- Answer in at most four sentences."""

PLAIN_PROMPT = """You answer questions about a book, using the passages in the message.
Give the passage number in brackets after each fact, like [2.3].
Answer in at most four sentences."""

CLOSED_BOOK_PROMPT = """You answer questions about the book "{title}".
Answer in at most four sentences."""


BROADEN_PROMPT = """You help to search a novel.
List up to 10 other single words that the novel may use to talk about what the question asks:
synonyms and closely related words. For "Is he ill?", you would list: sick illness disease fever
doctor hospital pain medicine health weak

Do not answer the question. Do not list names. Reply with the words only, separated by spaces."""
MAX_RELATED = 15


class State(TypedDict, total=False):
    question: str
    chapter: int
    related: str
    passages: list[Passage]
    answer: str


def build_companion(
    book: Book,
    model: BaseChatModel,
    mode: Mode = "locked",
    search: Search = keyword_search,
    broaden: bool = False,
    k: int = 10,
):
    """Build the graph. Call it with ``.invoke({"question": ..., "chapter": ...})``."""

    def find_related(state: State) -> State:
        if not broaden or mode == "closed_book":
            return {"related": ""}
        reply = model.invoke([("system", BROADEN_PROMPT), ("human", state["question"])])
        return {"related": " ".join(tokenize(reply.text)[:MAX_RELATED])}

    def retrieve(state: State) -> State:
        if mode == "closed_book":
            return {"passages": []}
        allowed = book.read_so_far(state["chapter"]) if mode == "locked" else book.passages
        return {"passages": search(allowed, state["question"], k, state["related"])}

    def after_retrieve(state: State) -> str:
        # With nothing to quote, a model would answer from memory. Do not even ask it.
        return "give_up" if mode == "locked" and not state["passages"] else "write_answer"

    def give_up(state: State) -> State:
        return {"answer": NOT_FOUND}

    def write_answer(state: State) -> State:
        prompt = {"locked": LOCKED_PROMPT, "plain": PLAIN_PROMPT, "closed_book": CLOSED_BOOK_PROMPT}
        system = prompt[mode].format(chapter=state["chapter"], title=book.title)
        context = "\n\n".join(f"[{p.id}] {p.text}" for p in state["passages"])
        human = f"Passages:\n\n{context}\n\n" if context else ""
        reply = model.invoke(
            [("system", system), ("human", f"{human}Question: {state['question']}")]
        )
        return {"answer": reply.text.strip()}

    graph = StateGraph(State)
    graph.add_node("find_related", find_related)
    graph.add_node("retrieve", retrieve)
    graph.add_node("give_up", give_up)
    graph.add_node("write_answer", write_answer)
    graph.add_edge(START, "find_related")
    graph.add_edge("find_related", "retrieve")
    graph.add_conditional_edges("retrieve", after_retrieve, ["give_up", "write_answer"])
    graph.add_edge("give_up", END)
    graph.add_edge("write_answer", END)
    return graph.compile()
