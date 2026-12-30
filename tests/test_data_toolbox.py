"""brewery data: stats, split and scrub over JSONL datasets.""" 
 
from types import SimpleNamespace

import pytest

from brewery_ai.data import toolbox  # type: ignore[attr-defined]


def _rows(n=10): 
    return [{"messages": [{"role": "user", "content": f"question {i}"}, {"role": "assistant", "content": "answer " + "x" * i}]} for i in range(n)] 
 
 
def test_read_and_write_rows_roundtrip(tmp_path): 
    path = tmp_path / "d.jsonl" 
    rows = [{"text": "hello"}, {"text": "world"}] 
    toolbox.write_rows(rows, path) 
    with open(path, "a", encoding="utf-8") as fh: 
        fh.write(chr(10) + "not json" + chr(10)) 
    assert toolbox.read_rows(path) == rows 
 
 
def test_row_texts_collects_messages_and_fields(): 
    row = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], "prompt": "p", "chosen": "c", "rejected": "r"} 
    assert toolbox.row_texts(row) == ["a", "b", "p", "c", "r"] 
 
 
def test_percentile_and_length_stats(): 
    assert toolbox.percentile([], 50) == 0.0  
    assert toolbox.percentile([1, 2, 3, 4], 50) == 2.5  
    stats = toolbox.length_stats(_rows(10)) 
    assert stats["rows"] == 10  
    assert stats["total_tokens"] > 0 and stats["mean_tokens"] > 0  
    assert stats["tokens"]["max"] >= stats["tokens"]["p50"] 
 
 
def test_estimate_tokens_uses_the_tokenizer_when_given(): 
    class Tok: 
        def __call__(self, text, add_special_tokens=False): 
            return {"input_ids": list(range(len(text)))} 
 
    assert toolbox.estimate_tokens("abcd", Tok()) == 4  
    assert toolbox.estimate_tokens("abcd", None) == 1  
    assert toolbox.estimate_tokens("", None) == 1  
 
 
def test_split_rows_is_deterministic_and_disjoint(): 
    rows = [{"i": i} for i in range(20)] 
    train, val = toolbox.split_rows(rows, val_frac=0.1, seed=7) 
    assert len(val) == 2 and len(train) == 18  
    seen = {r["i"] for r in train} | {r["i"] for r in val} 
    assert seen == set(range(20)) 
    assert not ({r["i"] for r in train} & {r["i"] for r in val}) 
    assert toolbox.split_rows(rows, val_frac=0.1, seed=7) == (train, val) 
 
 
def test_split_rows_keeps_a_training_row(): 
    train, val = toolbox.split_rows([{"i": 1}, {"i": 2}], val_frac=0.9) 
    assert len(train) == 1 and len(val) == 1  
    assert toolbox.split_rows([]) == ([], []) 
    with pytest.raises(ValueError): 
        toolbox.split_rows([{"i": 1}], val_frac=1.5) 
 
 
def test_scrub_text_redacts_each_pattern(): 
    text = "mail me at jo@example.com or call +31 612 345 678, card 4111 1111 1111 1111, host 192.168.1.10" 
    cleaned, counts = toolbox.scrub_text(text) 
    assert "[email]" in cleaned and "[phone]" in cleaned and "[card]" in cleaned and "[ip]" in cleaned 
    assert counts == {"email": 1, "ip": 1, "card": 1, "phone": 1} 
 
 
def test_scrub_text_leaves_clean_text_alone(): 
    cleaned, counts = toolbox.scrub_text("no secrets here, version 2.0") 
    assert cleaned == "no secrets here, version 2.0" and counts == {}


def test_scrub_text_redacts_a_seven_digit_phone():
    cleaned, counts = toolbox.scrub_text("call 555-1234 now")
    assert cleaned == "call [phone] now" and counts == {"phone": 1} 
 
 
def test_scrub_file_scrubs_nested_rows(tmp_path): 
    src = tmp_path / "in.jsonl" 
    dst = tmp_path / "out.jsonl" 
    toolbox.write_rows([{"messages": [{"role": "user", "content": "ping 10.0.0.1"}], "meta": {"email": "a@b.co"}}], src) 
    counts, n = toolbox.scrub_file(src, dst) 
    assert n == 1 and counts["ip"] == 1 and counts["email"] == 1  
    row = toolbox.read_rows(dst)[0] 
    assert row["messages"][0]["content"] == "ping [ip]" 
    assert row["meta"]["email"] == "[email]" 
 
 
def test_cli_data_commands(tmp_path): 
    from brewery_ai import cli
 
    path = tmp_path / "d.jsonl" 
    toolbox.write_rows(_rows(5), path) 
    assert cli._data(SimpleNamespace(data_cmd="stats", path=str(path), json=True)) == 0  
    assert cli._data(SimpleNamespace(data_cmd="split", path=str(path), val_frac=0.2, seed=1, out_dir=str(tmp_path))) == 0  
    assert (tmp_path / "d.train.jsonl").exists() and (tmp_path / "d.val.jsonl").exists() 
    assert cli._data(SimpleNamespace(data_cmd="scrub", path=str(path), out=str(tmp_path / "clean.jsonl"))) == 0  
    assert (tmp_path / "clean.jsonl").exists() 
 
 
def test_cli_data_is_registered(): 
    from brewery_ai import cli
 
    args = cli._parser().parse_args(["data", "stats", "d.jsonl", "--json"]) 
    assert args.cmd == "data" and args.data_cmd == "stats" and args.json is True 


def test_length_stats_counts_embedding_triplets():
    rows = [{"anchor": "a" * 40, "positive": "b" * 40, "negative": "c" * 40} for _ in range(3)]
    info = toolbox.length_stats(rows)
    assert info["total_tokens"] > 0 and info["mean_tokens"] > 0
