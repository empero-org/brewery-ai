"""brewery eval report: markdown rendering from eval_summary.json and eval.jsonl.""" 
 
import json

from brewery_ai.train.eval import render_report, write_report

SUMMARY = { 
    "suite": "core", "job_id": "job-1", "created": "2026-12-14T10:00:00+00:00", 
    "n": 4, "passed": 3, "pass_rate": 0.75, "threshold": 0.8, 
    "metrics": {"mean_words": 42.5, "mean_repetition": 0.01, "truncated": 1, "clean_stop_rate": 0.75}, 
    "perplexity": {"n": 2, "mean": 12.5, "baseline_mean": 14.0, "delta": -1.5}, 
    "gate": False, "gate_reasons": ["pass_rate 0.75 below threshold 0.8"], 
} 
 
ROWS = [ 
    {"index": 0, "prompt": "hello", "completion": "hi", "checks": {}, "passed": True}, 
    {"index": 1, "prompt": "say | pipe", "completion": "oops" + chr(10) + "line", "checks": {"has_keyword": False, "not_truncated": True}, "passed": False}, 
] 
 
 
def test_render_report_contains_the_headline_and_metrics(): 
    text = render_report(SUMMARY, ROWS) 
    assert text.startswith("# Eval report: core (job-1)") 
    assert "**Gate:** FAIL" in text 
    assert "**Passed:** 3/4 (75.0%)" in text 
    assert "| mean_words | 42.5 |" in text 
    assert "## Perplexity" in text and "| 2 | 12.5 | 14 | -1.5 |" in text 
    assert "- pass_rate 0.75 below threshold 0.8" in text 
 
 
def test_render_report_lists_failures_with_escaped_pipes(): 
    text = render_report(SUMMARY, ROWS) 
    assert "## Failures" in text 
    assert "say \\| pipe" in text and "oops line" in text 
    assert "has_keyword" in text and "not_truncated" not in text 
    assert text.count(chr(10) + "| 1 |") == 1  
 
 
def test_render_report_without_rows_or_perplexity(): 
    summary = {"suite": "s", "job_id": "j", "n": 0, "passed": 0, "pass_rate": 0.0, "threshold": 0.5, "gate": True, "gate_reasons": []} 
    text = render_report(summary) 
    assert "**Gate:** PASS" in text 
    assert "## Perplexity" not in text and "## Failures" not in text and "## Metrics" not in text 
 
 
def test_render_report_says_no_failures_when_all_passed(): 
    text = render_report(SUMMARY, [ROWS[0]]) 
    assert "No failed items." in text 
 
 
def test_write_report_reads_summary_and_rows(tmp_path): 
    (tmp_path / "eval_summary.json").write_text(json.dumps(SUMMARY), encoding="utf-8") 
    (tmp_path / "eval.jsonl").write_text(chr(10).join(json.dumps(r) for r in ROWS) + chr(10), encoding="utf-8") 
    path = write_report(tmp_path) 
    assert path == tmp_path / "eval_report.md" 
    text = path.read_text(encoding="utf-8") 
    assert "Eval report: core" in text and "has_keyword" in text 
 
 
def test_write_report_without_rows_file(tmp_path): 
    (tmp_path / "eval_summary.json").write_text(json.dumps(SUMMARY), encoding="utf-8") 
    path = write_report(tmp_path) 
    assert "## Failures" not in path.read_text(encoding="utf-8") 
 
 
def test_cli_eval_report_is_registered(): 
    from brewery_ai import cli
 
    args = cli._parser().parse_args(["eval", "report", "run_dir", "--out", "r.md"]) 
    assert args.cmd == "eval" and args.eval_cmd == "report" and args.out == "r.md" and args.run_dir == "run_dir" 
