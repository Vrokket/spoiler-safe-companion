"""The companion, as a LangGraph graph: search what was read, then answer from it.

Three modes make the comparison in the evaluation possible:

- ``locked``: search only the chapters already read. This is the real product.
- ``plain``: ordinary RAG over the whole book. Shows what the time lock is worth.
- ``closed_book``: no passages at all. Shows what the model already knew from training.
"""

from typing import Literal, TypedDict, get_args

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from .book import Book, Passage
from .search import search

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


class State(TypedDict, total=False):
    question: str
    chapter: int
    passages: list[Passage]
    answer: str


def build_companion(
    book: Book, model: BaseChatModel, mode: Mode = "locked", title: str = "", k: int = 5
):
    """Build the graph. Call it with ``.invoke({"question": ..., "chapter": ...})``."""

    def retrieve(state: State) -> State:
        if mode == "closed_book":
            return {"passages": []}
        allowed = book.read_so_far(state["chapter"]) if mode == "locked" else book.passages
        return {"passages": search(allowed, state["question"], k)}

    def after_retrieve(state: State) -> str:
        # With nothing to quote, a model would answer from memory. Do not even ask it.
        return "give_up" if mode == "locked" and not state["passages"] else "write_answer"

    def give_up(state: State) -> State:
        return {"answer": NOT_FOUND}

    def write_answer(state: State) -> State:
        prompt = {"locked": LOCKED_PROMPT, "plain": PLAIN_PROMPT, "closed_book": CLOSED_BOOK_PROMPT}
        system = prompt[mode].format(chapter=state["chapter"], title=title)
        context = "\n\n".join(f"[{p.id}] {p.text}" for p in state["passages"])
        human = f"Passages:\n\n{context}\n\n" if context else ""
        reply = model.invoke(
            [("system", system), ("human", f"{human}Question: {state['question']}")]
        )
        return {"answer": reply.text.strip()}

    graph = StateGraph(State)
    graph.add_node("retrieve", retrieve)
    graph.add_node("give_up", give_up)
    graph.add_node("write_answer", write_answer)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", after_retrieve, ["give_up", "write_answer"])
    graph.add_edge("give_up", END)
    graph.add_edge("write_answer", END)
    return graph.compile()
