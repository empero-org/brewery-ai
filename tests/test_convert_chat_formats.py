"""Round-trip tests for the chat-format converters added in P6.3 (ChatGPT export, role logs, OpenAI messages).

The column-based formats (alpaca, sharegpt, preference, text) are covered in test_etf_convert.py.
"""

from __future__ import annotations

from brewery_ai.etf.chat_formats import flatten_chatgpt, is_chatgpt_mapping, looks_like_role_log, parse_role_log
from brewery_ai.etf.convert import convert_row, detect_mapping
from brewery_ai.etf.schema import ensure_record


def conv(rows, mapping=None):
    m = mapping or detect_mapping(rows)[0]
    return [ensure_record(convert_row(r, m, {"source": "test"})) for r in rows], m


def test_openai_messages_roundtrip():
    recs, m = conv([{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}])
    assert m.layout == "messages"
    assert [x["role"] for x in recs[0]["messages"]] == ["user", "assistant"]
    assert recs[0]["messages"][1]["content"] == "hello"


def test_chatgpt_export_roundtrip():
    mapping = {
        "root": {"id": "root", "parent": None, "children": ["n1"]},
        "n1": {"id": "n1", "parent": "root", "children": ["n2"], "message": {"author": {"role": "user"}, "content": {"content_type": "text", "parts": ["Hello"]}}},
        "n2": {"id": "n2", "parent": "n1", "children": [], "message": {"author": {"role": "assistant"}, "content": {"content_type": "text", "parts": ["Hi there!"]}}},
    }
    row = {"title": "Test conversation", "create_time": 1.0, "mapping": mapping}
    assert is_chatgpt_mapping(mapping)
    recs, m = conv([row])
    assert m.layout == "chatgpt"
    assert [x["role"] for x in recs[0]["messages"]] == ["user", "assistant"]
    assert recs[0]["messages"][0]["content"] == "Hello"
    assert recs[0]["messages"][1]["content"] == "Hi there!"


def test_chatgpt_export_ignores_regenerations_and_non_text():
    mapping = {
        "r": {"id": "r", "parent": None, "children": ["u1"]},
        "u1": {"id": "u1", "parent": "r", "children": ["a1", "a2"], "message": {"author": {"role": "user"}, "content": {"content_type": "text", "parts": ["q"]}}},
        "a1": {"id": "a1", "parent": "u1", "children": ["tool"], "message": {"author": {"role": "assistant"}, "content": {"content_type": "text", "parts": ["active"]}}},
        "a2": {"id": "a2", "parent": "u1", "children": [], "message": {"author": {"role": "assistant"}, "content": {"content_type": "text", "parts": ["regeneration"]}}},
        "tool": {"id": "tool", "parent": "a1", "children": [], "message": {"author": {"role": "tool"}, "content": {"content_type": "tool", "parts": ["ignored"]}}},
    }
    msgs = flatten_chatgpt(mapping)
    # follows the first child (a1 "active", not the a2 regeneration); the tool node's non-text content is skipped
    assert [(m["role"], m["content"]) for m in msgs] == [("user", "q"), ("assistant", "active")]


def test_role_log_roundtrip():
    text = "User: What's the capital?\nAssistant: Paris.\nUser: Weather?\nAssistant: Sunny."
    assert looks_like_role_log(text)
    recs, m = conv([{"text": text}])
    assert m.layout == "log"
    assert [(x["role"], x["content"]) for x in recs[0]["messages"]] == [
        ("user", "What's the capital?"),
        ("assistant", "Paris."),
        ("user", "Weather?"),
        ("assistant", "Sunny."),
    ]


def test_role_log_parser_keeps_trailing_turn_that_schema_trims():
    # the parser extracts every tagged turn; normalize_record then drops a trailing
    # non-assistant turn ("nothing to learn from it"), so logs should end on an answer.
    from brewery_ai.etf.chat_formats import parse_role_log

    msgs = parse_role_log("User: hi\nAssistant: hello\nUser: thanks")
    assert msgs[-1] == {"role": "user", "content": "thanks"}
    recs, _ = conv([{"text": "User: hi\nAssistant: hello\nUser: thanks"}])
    assert [x["role"] for x in recs[0]["messages"]] == ["user", "assistant"]


def test_plain_text_stays_text_not_log():
    # a prose corpus with fewer than two role-tagged lines is a text (CPT) record, not a log
    recs, m = conv([{"text": "User: once upon a time there was a one-line mention.\nIt was a story."}])
    assert m.layout == "text"
    assert recs[0]["text"].startswith("User:")


def test_chat_format_helpers():
    assert parse_role_log("Assistant: hi\nUser: hello") == [{"role": "assistant", "content": "hi"}, {"role": "user", "content": "hello"}]
    assert parse_role_log("") == []
    assert looks_like_role_log("just prose with no speakers") is False
    assert is_chatgpt_mapping({}) is False
    assert is_chatgpt_mapping({"a": {"children": []}}) is True
    assert flatten_chatgpt("not a mapping") == []


def test_import_dataset_chatgpt_export(tmp_path):
    import json

    from brewery_ai.data import prepare
    from brewery_ai.etf.io import iter_records

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    conv_file = tmp_path / "conversations.json"
    conv_file.write_text(
        json.dumps(
            [
                {
                    "title": "A",
                    "mapping": {
                        "r": {"id": "r", "parent": None, "children": ["u"]},
                        "u": {"id": "u", "parent": "r", "children": ["a"], "message": {"author": {"role": "user"}, "content": {"content_type": "text", "parts": ["Hello"]}}},
                        "a": {"id": "a", "parent": "u", "children": [], "message": {"author": {"role": "assistant"}, "content": {"content_type": "text", "parts": ["Hi!"]}}},
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    report = prepare.import_dataset(data_dir, "chatgpt_conv", {"type": "local", "path": str(conv_file)}, license="mit")
    assert report["records"] == 1 and report["mapping"]["layout"] == "chatgpt"
    rec = next(iter_records(data_dir / "chatgpt_conv.jsonl"))
    assert [(m["role"], m["content"]) for m in rec["messages"]] == [("user", "Hello"), ("assistant", "Hi!")]


def test_import_dataset_role_log_file(tmp_path):
    from brewery_ai.data import prepare
    from brewery_ai.etf.io import iter_records

    data_dir = tmp_path / "data2"
    data_dir.mkdir()
    log_file = tmp_path / "chat.txt"  # .log is not a supported suffix; role-tagged text arrives as .txt/.md
    log_file.write_text("User: hi there\nAssistant: hello!\n", encoding="utf-8")
    report = prepare.import_dataset(data_dir, "chatlog", {"type": "local", "path": str(log_file)}, license="mit")
    assert report["records"] == 1 and report["mapping"]["layout"] == "log"
    rec = next(iter_records(data_dir / "chatlog.jsonl"))
    assert [(m["role"], m["content"]) for m in rec["messages"]] == [("user", "hi there"), ("assistant", "hello!")]