import json

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from spoilersafe import cli


def test_eval_saves_every_answer(monkeypatch, tmp_path, capsys):
    answers = (AIMessage("Hyde and Jekyll are the same person.") for _ in range(100))
    monkeypatch.setattr(cli, "load_model", lambda: GenericFakeChatModel(messages=answers))
    out = tmp_path / "results" / "run.json"

    cli.main(["eval", "--out", str(out)])

    results = json.loads(out.read_text(encoding="utf-8"))
    assert list(results) == ["locked", "plain", "closed_book"]
    assert all(len(result["rows"]) == 16 for result in results.values())
    assert results["plain"]["leak_rate"] > 0.5
    assert "SPOILER" in capsys.readouterr().out


class ResponseError(Exception):
    """Same name and module as the error of the ollama package, which is optional."""


ResponseError.__module__ = "ollama._types"


class ConnectError(Exception):
    """Same name as the error of httpx when nothing is listening."""


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ConnectionError("Failed to connect to Ollama."), "Open the Ollama app"),
        (ConnectError("[Errno 111] Connection refused"), "Open the Ollama app"),
        (ResponseError('model "bge-m3" not found, try pulling it first'), "ollama pull bge-m3"),
        (ResponseError("model 'gemma4:26b' not found"), "ollama pull gemma4:26b"),
        (ResponseError("llama-server process has terminated: CUDA error"), "Ollama crashed"),
    ],
)
def test_ollama_problems_are_explained_in_one_message(monkeypatch, error, expected):
    def fail():
        raise error

    monkeypatch.setenv("SPOILERSAFE_MODEL", "ollama:test")
    monkeypatch.setattr(cli, "load_model", fail)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["ask", "Who is Hyde?", "--chapter", "2", "--basic-search"])
    assert expected in str(stopped.value)


def test_other_errors_are_not_hidden(monkeypatch):
    def fail():
        raise RuntimeError("a real bug")

    monkeypatch.setattr(cli, "load_model", fail)
    with pytest.raises(RuntimeError):
        cli.main(["ask", "Who is Hyde?", "--chapter", "2"])
