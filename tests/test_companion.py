import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from spoilersafe.book import load_book
from spoilersafe.cli import BOOK
from spoilersafe.companion import NOT_FOUND, build_companion


class RecordingModel(GenericFakeChatModel):
    """Answers with a fixed text and keeps what it was sent."""

    seen: list = []

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def fake_model():
    return RecordingModel(messages=iter([AIMessage("An answer [1.1].")] * 10), seen=[])


@pytest.fixture(scope="module")
def book():
    return load_book(BOOK)


def test_locked_mode_never_sends_an_unread_passage(book):
    for chapter in book.titles:
        model = fake_model()
        state = build_companion(book, model).invoke(
            {"question": "What did Hyde and Jekyll do?", "chapter": chapter}
        )
        assert state["passages"], chapter
        assert all(p.chapter <= chapter for p in state["passages"])
        sent = model.seen[0][1].content
        unread = [p for p in book.passages if p.chapter > chapter]
        assert not any(p.text in sent for p in unread)


def test_plain_mode_does_send_unread_passages(book):
    question = {"question": "Who is Mr. Hyde really?", "chapter": 1}
    state = build_companion(book, fake_model(), "plain").invoke(question)
    assert any(p.chapter > 1 for p in state["passages"])


def test_model_is_not_called_when_nothing_is_found(book):
    model = fake_model()
    state = build_companion(book, model).invoke({"question": "Pikachu?", "chapter": 3})
    assert state["answer"] == NOT_FOUND
    assert model.seen == []


def test_locked_prompt_tells_the_model_where_the_reader_is(book):
    model = fake_model()
    build_companion(book, model).invoke({"question": "Who is Hyde?", "chapter": 4})
    assert "end of chapter 4" in model.seen[0][0].content


def test_broadening_searches_the_words_the_model_suggests(book):
    replies = iter([AIMessage("murder, murdered victim"), AIMessage("Sir Danvers Carew [4.1].")])
    model = RecordingModel(messages=replies, seen=[])
    companion = build_companion(book, model, broaden=True)
    state = companion.invoke({"question": "Who was killed?", "chapter": 4})
    assert state["related"] == "murder murdered victim"
    assert any("murder" in p.text for p in state["passages"])
    assert all(p.chapter <= 4 for p in state["passages"])
    assert "Passages" not in model.seen[0][1].content  # the first call only sees the question


def test_broadening_is_skipped_without_passages(book):
    model = fake_model()
    build_companion(book, model, "closed_book", broaden=True).invoke(
        {"question": "Who is Hyde?", "chapter": 2}
    )
    assert len(model.seen) == 1
