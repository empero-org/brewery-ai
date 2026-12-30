"""Active data selection and closed-loop ETF curation."""

from __future__ import annotations

import json

from brewery_ai.etf.curate import curate_records, heuristic_score, select_records
from brewery_ai.etf.io import read_records


def _text(text: str) -> dict:
    return {"text": text}


def test_heuristic_score_penalizes_empty_short_and_repetitive():
    assert heuristic_score(_text("")) == 0.0
    assert heuristic_score(_text("ok")) < 1.0
    assert heuristic_score(_text("the quick brown fox jumps over the lazy dog " * 3)) < 1.0
    assert heuristic_score(_text("a useful and sufficiently long training example")) == 1.0


def test_select_records_uses_loss_and_diversity():
    records = [_text("alpha beta gamma delta"), _text("alpha beta gamma delta"), _text("completely different topic here")]
    kept, report = select_records(records, top_k=2, loss_scorer=lambda _r, i: [0.1, 5.0, 0.2][i], diversity_weight=0.5)
    assert len(kept) == 2
    assert report["kept"] == 2
    assert report["policy"]["loss_scorer"] is True
    # the high-loss duplicate is selected, and the diverse third record beats the duplicate
    assert kept[0]["text"] == "alpha beta gamma delta"
    assert kept[1]["text"] == "completely different topic here"


def test_curate_records_dedupes_filters_and_regenerates():
    records = [_text("dup"), _text("dup"), _text("short"), _text("a sufficiently long useful example")]
    regenerated = []

    def regenerate(record):
        regenerated.append(record["text"])
        return _text("regenerated sufficiently long useful example")

    kept, report = curate_records(records, min_chars=4, keep_fraction=1.0, regenerate=regenerate, max_regenerations=1)
    assert report["dedupe"]["exact_duplicates"] == 1
    assert report["regenerated"] == 1
    assert regenerated == ["short"]
    assert len(kept) == 2
    assert any(r["text"].startswith("regenerated") for r in kept)


def test_cli_etf_select_writes_output_and_manifest(tmp_path, capsys):
    from brewery_ai import cli

    source = tmp_path / "data.jsonl"
    records = [_text("first sufficiently long example"), _text("second sufficiently long example"), _text("third sufficiently long example")]
    source.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    losses = tmp_path / "losses.json"
    losses.write_text(json.dumps([0.1, 9.0, 0.2]), encoding="utf-8")
    assert cli.main(["etf", "select", str(source), "--top-k", "2", "--losses", str(losses)]) == 0
    report = json.loads(capsys.readouterr().out)
    out = tmp_path / "data.selected.jsonl"
    manifest = tmp_path / "data.selected.jsonl.manifest.json"
    assert report["kept"] == 2 and out.is_file() and manifest.is_file()
    selected = read_records(out)
    assert len(selected) == 2
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["selection"]["policy"]["top_k"] == 2
    assert data["dataset_sha256"]
