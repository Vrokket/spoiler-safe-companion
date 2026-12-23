import json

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
