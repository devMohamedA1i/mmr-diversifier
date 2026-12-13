import json

from rag_mmr_diversifier import Candidate, explain_mmr, mmr_select
from rag_mmr_diversifier.cli import main


def candidates():
    return [
        Candidate("a", "sqlite wal mode storage", 1.0),
        Candidate("b", "sqlite wal mode storage engine", 0.95),
        Candidate("c", "python asyncio event loop", 0.6),
    ]


def test_mmr_diversifies():
    selected = mmr_select(candidates(), top_k=2, lambda_mult=0.5)
    assert selected[0].id == "a"
    assert selected[1].id == "c"


def test_relevance_only_lambda_one():
    selected = mmr_select(candidates(), top_k=2, lambda_mult=1.0)
    assert [c.id for c in selected] == ["a", "b"]


def test_explain_and_cli(tmp_path, capsys):
    rows = [
        {"id": "a", "text": "one", "relevance": 1},
        {"id": "b", "text": "two", "relevance": 0.5},
    ]
    path = tmp_path / "c.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert explain_mmr(candidates(), ["a", "c"])
    assert main([str(path), "--json"]) == 0
    assert '"selected"' in capsys.readouterr().out
