"""ETF curation: dedupe (exact + near), filters, quality flags, and the CLI wiring."""

from __future__ import annotations

import json

from brewery_ai.etf.curate import dedupe, filter_records, normalize_text, quality_report, repetition_score
from brewery_ai.etf.io import read_records


def _trace(user: str, assistant: str) -> dict:
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]}


def _text(t: str) -> dict:
    return {"text": t}


def test_normalize_text_folds_case_punctuation_whitespace():
    # punctuation and case fold; word spacing is PRESERVED ("5+5" -> "55", "5 5" stays "5 5")
    assert normalize_text("What is 5+5?") == normalize_text("what is   5+5.")
    assert normalize_text("a b") != normalize_text("ab")
    assert normalize_text("Hello, WORLD!") == "hello world"


def test_exact_dedupe():
    kept, stats = dedupe([_text("a"), _text("a"), _text("b")])
    assert len(kept) == 2
    assert stats == {"exact_duplicates": 1, "near_duplicates": 0}


def test_near_dedupe():
    records = [_trace("What is 5+5?", "10"), _trace("what is 5+5.", "10"), _trace("other", "x")]
    kept, stats = dedupe(records, near=True)
    assert len(kept) == 2
    assert stats["near_duplicates"] == 1
    kept2, stats2 = dedupe(records)  # exact-only keeps both variants
    assert len(kept2) == 3
    assert stats2["near_duplicates"] == 0


def test_filter_rules():
    records = [_text("short"), _text("a " * 30), _text("keep this one, it mentions python"), _text("")]
    kept, dropped = filter_records(records, min_chars=10)
    assert len(kept) == 2 and dropped["too_short"] == 2
    kept, dropped = filter_records(records, contains="python")
    assert len(kept) == 1 and dropped["missing_contains"] == 3
    kept, dropped = filter_records(records, exclude="python")
    assert len(kept) == 2 and dropped["matches_exclude"] == 1 and dropped["too_short"] == 1  # the empty record also trips min_chars=1
    kept, dropped = filter_records(records, regex=r"^a ")
    assert len(kept) == 1 and dropped["regex_mismatch"] == 3
    kept, dropped = filter_records([_text("x" * 50)], max_chars=10)
    assert len(kept) == 0 and dropped["too_long"] == 1


def test_repetition_score():
    rep = "the quick brown fox jumps over the lazy dog " * 3
    assert repetition_score(rep) > 0.5
    assert repetition_score("a completely normal sentence about weather") == 0.0


def test_quality_flags():
    records = [_trace("What is 5+5?", "10"), _trace("what is 5+5.", "10"), _text("ok"), _trace("hi", "")]
    report = quality_report(records)
    flags = report["flags"]
    assert report["records"] == 4
    assert flags.get("near_duplicate") == 1
    assert flags.get("too_short") == 4  # both "10" answers, "ok", and the empty-assistant trace
    assert flags.get("empty_assistant") == 1
    assert report["flagged_examples"]


def test_cli_dedupe_and_quality(tmp_path, capsys):
    from brewery_ai import cli

    f = tmp_path / "data.jsonl"
    f.write_text(
        "\n".join(json.dumps(r) for r in (_text("dup"), _text("dup"), _text("unique here"))) + "\n",
        encoding="utf-8",
    )
    assert cli.main(["etf", "dedupe", str(f)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["input"] == 3 and report["kept"] == 2 and report["exact_duplicates"] == 1
    out = tmp_path / "data.deduped.jsonl"
    assert out.is_file()
    assert [r["text"] for r in read_records(out)] == ["dup", "unique here"]

    assert cli.main(["etf", "quality", str(f)]) == 0
    q = json.loads(capsys.readouterr().out)
    assert q["records"] == 3 and q["flags"].get("exact_duplicate") == 1

    assert cli.main(["etf", "filter", str(f), "--min-chars", "8"]) == 0
    fr = json.loads(capsys.readouterr().out)
    assert fr["kept"] == 1 and fr["dropped"] == {"too_short": 2}
    assert (tmp_path / "data.filtered.jsonl").is_file()