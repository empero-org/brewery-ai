"""CLI wiring for export (GGUF conversion, merge help, guard errors) and the push token guard."""

from __future__ import annotations

import json

from brewery_ai import cli  # type: ignore[attr-defined]


def test_parser_accepts_gguf_flags_without_out():
    args = cli._parser().parse_args(["export", "run_dir", "--gguf", "model.gguf", "--quant", "Q6_K", "--no-smoke-test"])
    assert args.gguf == "model.gguf"
    assert args.quant == "Q6_K"
    assert args.out is None
    assert args.no_smoke_test is True
    assert args.llama_cpp_dir is None


def test_export_requires_out_or_gguf(capsys):
    rc = cli.main(["export", "some_run_dir"])
    assert rc == 2
    assert "--gguf" in capsys.readouterr().out


def test_export_gguf_dispatch(monkeypatch, capsys):
    calls: dict = {}

    def fake_gguf(run_dir, out_path, *, quant="Q4_K_M", llama_cpp_dir=None, smoke_test=True):
        calls.update(run_dir=run_dir, out_path=out_path, quant=quant, llama_cpp_dir=llama_cpp_dir, smoke_test=smoke_test)
        return {"gguf": out_path, "quant": quant}

    monkeypatch.setattr("brewery_ai.train.export.export_gguf", fake_gguf)
    rc = cli.main(["export", "run_x", "--gguf", "out.gguf", "--quant", "Q8_0", "--no-smoke-test"])
    assert rc == 0
    assert calls == {"run_dir": "run_x", "out_path": "out.gguf", "quant": "Q8_0", "llama_cpp_dir": None, "smoke_test": False}
    assert json.loads(capsys.readouterr().out.strip())["quant"] == "Q8_0"


def test_export_gguf_guard_errors_return_1(monkeypatch, capsys):
    def boom(run_dir, out_path, **kwargs):
        raise FileNotFoundError("llama.cpp not found for GGUF export.")

    monkeypatch.setattr("brewery_ai.train.export.export_gguf", boom)
    rc = cli.main(["export", "run_x", "--gguf", "out.gguf"])
    assert rc == 1
    assert "llama.cpp not found" in capsys.readouterr().out


def test_export_run_guard_errors_return_1(monkeypatch, capsys):
    def boom(run_dir, out_dir, **kwargs):
        raise FileNotFoundError("final does not exist: the run has not finished")

    monkeypatch.setattr("brewery_ai.train.export.export_run", boom)
    rc = cli.main(["export", "run_x", "--out", "out_dir"])
    assert rc == 1
    assert "has not finished" in capsys.readouterr().out


def test_push_without_token_fails_cleanly(monkeypatch, capsys):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr("brewery_ai.data.hub.hf_token", lambda: None)
    rc = cli.main(["push", "some_folder", "--repo", "user/model"])
    assert rc == 1
    assert "token" in capsys.readouterr().out.lower()