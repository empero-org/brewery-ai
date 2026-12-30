"""Evaluate a finished run against an eval suite (worker side).

An eval suite is a YAML or JSON file (JSON parses as YAML, so one loader covers both)::

    name: grandma-kitchen
    defaults:                 # optional, applied to every item
      system: null
      max_new_tokens: 256
    items:
      - prompt: "How do I make pancake batter?"   # or: messages: [...]
        system: "..."            # optional override
        max_new_tokens: 300      # optional override
        expect:                  # optional deterministic checks; every check declared here gates the item
          format: json           # "json" -> the completion must parse as JSON (code fences allowed)
          contains: "flour"      # substring that must appear
          regex: "\\d+ minutes"   # pattern that must match (re.DOTALL)
          min_words: 10
          max_words: 200
          allow_truncated: false # default: a completion that hit max_new_tokens fails the item
        reference: "..."         # optional gold answer -> perplexity of the reference under the model

Outputs, both relative to the run folder when not absolute:

* ``eval.jsonl`` — one row per item: prompt, completion, words, repetition, truncated,
  checks, passed, perplexity (when a reference was given).
* ``eval_summary.json`` — the aggregate: n, passed, pass_rate, metric means, and the
  ``gate`` boolean. The gate passes when pass_rate >= threshold and (with a baseline
  summary) pass_rate did not drop more than ``tolerance`` below the baseline. The brew
  loop and regression checks read this boolean; nothing else has to interpret numbers.

Exit codes for ``brewery eval``: 0 = gate passed, 1 = error, 2 = gate failed.

Kept light on purpose: only ``yaml``, ``pydantic`` (via train.config) and, inside the
functions that need them, ``torch``/``transformers`` — so the control plane can import the
pure helpers (``load_suite``, ``completion_metrics``, ``cluster_failures``, ``apply_gate``);
only the harness (``run_eval``) needs the worker's torch.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from brewery_ai.train.config import TrainJob

log = logging.getLogger("brewery.eval")

REPETITION_N = 4  # word n-grams
REPETITION_LIMIT = 0.3  # reported as a metric; only gates when declared via expect
_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_+-]*\s*\n|\n?\s*```\s*$")


# -- suite loading -----------------------------------------------------------


def load_suite(path: str | Path) -> dict[str, Any]:
    """Read a suite file (YAML or JSON) and normalise it to ``{name, items, defaults}``."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        suite = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"eval suite {path} is not valid YAML/JSON: {exc}") from exc
    if not isinstance(suite, dict):
        raise ValueError(f"eval suite {path} must be a mapping with an 'items' list")
    items_raw = suite.get("items")
    if items_raw is None:  # tolerate a bare list of prompts under 'prompts'
        items_raw = suite.get("prompts") or []
    if not isinstance(items_raw, list) or not items_raw:
        raise ValueError(f"eval suite {path} has no items (give a non-empty 'items' list)")
    items: list[dict[str, Any]] = []
    defaults = suite.get("defaults") or {}
    if not isinstance(defaults, dict):
        raise ValueError(f"eval suite {path}: 'defaults' must be a mapping")
    for i, item in enumerate(items_raw):
        if isinstance(item, str):
            item = {"prompt": item}
        if not isinstance(item, dict):
            raise ValueError(f"eval suite {path}: item {i} must be a string or a mapping")
        item = dict(item)
        item.setdefault("max_new_tokens", defaults.get("max_new_tokens", 256))
        if "system" not in item and defaults.get("system") is not None:
            item["system"] = defaults["system"]
        if "prompt" not in item and "messages" not in item:
            raise ValueError(f"eval suite {path}: item {i} needs a 'prompt' or 'messages'")
        expect = item.get("expect")
        if expect is not None and not isinstance(expect, dict):
            raise ValueError(f"eval suite {path}: item {i} 'expect' must be a mapping")
        if isinstance(expect, dict):
            for key in ("contains", "regex"):
                if key in expect and not isinstance(expect[key], str):
                    raise ValueError(f"eval suite {path}: item {i} 'expect.{key}' must be a string (got {type(expect[key]).__name__}); use 'regex' with alternation for alternatives")
        items.append(item)
    return {"name": str(suite.get("name") or Path(path).stem), "items": items, "defaults": defaults}


# -- deterministic metrics (pure, no torch) ------------------------------------


def word_count(text: str) -> int:
    return len(text.split())


def repetition_rate(text: str, n: int = REPETITION_N) -> float:
    """Fraction of word n-grams that repeat an earlier n-gram (0.0 = none, 1.0 = all repeats)."""
    words = text.split()
    total = len(words) - n + 1
    if total <= 0:
        return 0.0
    seen: set[tuple[str, ...]] = set()
    dups = 0
    for i in range(total):
        gram = tuple(words[i : i + n])
        if gram in seen:
            dups += 1
        else:
            seen.add(gram)
    return dups / total


def strip_fences(text: str) -> str:
    return _FENCE_RE.sub("", text.strip()).strip()


def parse_json(text: str) -> Any | None:
    try:
        return json.loads(strip_fences(text))
    except ValueError:
        return None


REGEX_TEXT_LIMIT = 32_000  # a suite regex runs on at most this many chars: catastrophic backtracking on a huge completion is not worth a hung worker


def _regex_ok(text: str, pattern: str) -> bool:
    try:
        return re.search(pattern, text[:REGEX_TEXT_LIMIT], re.DOTALL) is not None
    except re.error:
        return False


def _length_drift(words: int, expect: dict[str, Any], ref_words: int | None) -> float | None:
    """Relative deviation from a declared ``target_words``, else from the reference length (0.0 = exact)."""
    target = expect.get("target_words")
    if target is not None:
        target = int(target)
        if target > 0:
            return round(abs(words - target) / target, 3)
        return None
    if ref_words:
        return round(abs(words - ref_words) / ref_words, 3)
    return None


def completion_metrics(text: str, *, reference: str | None = None, expect: dict[str, Any] | None = None, truncated: bool = False) -> dict[str, Any]:
    """Every deterministic metric for one completion — the reported pack, no gating here.

    :func:`evaluate_completion` turns the subset the suite declared in ``expect`` into a
    pass/fail gate; this is what lands in each ``eval.jsonl`` row and is aggregated into
    the summary. Length metrics need a ``reference`` answer or ``expect.target_words``.
    """
    expect = expect or {}
    words = word_count(text)
    ref_words = word_count(reference) if reference else None
    fmt = expect.get("format")
    return {
        "words": words,
        "chars": len(text),
        "repetition": round(repetition_rate(text), 4),
        "format_json": (parse_json(text) is not None) if fmt == "json" else None,
        "contains": (str(expect["contains"]) in text) if "contains" in expect else None,
        "regex": _regex_ok(text, str(expect["regex"])) if "regex" in expect else None,
        "min_words": (words >= int(expect["min_words"])) if "min_words" in expect else None,
        "max_words": (words <= int(expect["max_words"])) if "max_words" in expect else None,
        "stopped_cleanly": not truncated,  # the model emitted a stop token before max_new_tokens
        "length_ratio": round(words / ref_words, 3) if ref_words else None,
        "length_drift": _length_drift(words, expect, ref_words),
    }


def evaluate_completion(completion: str, expect: dict[str, Any] | None, truncated: bool) -> tuple[dict[str, Any], bool]:
    """Run the suite's declared checks over one completion.

    Returns ``(checks, passed)``. Only checks declared in ``expect`` gate the item;
    truncation gates it too unless ``expect.allow_truncated`` is true. Word count and
    repetition are always *reported* (they live in the row), but never gate on their own.
    """
    expect = expect or {}
    m = completion_metrics(completion, expect=expect, truncated=truncated)
    checks: dict[str, Any] = {}
    fmt = expect.get("format")
    if fmt == "json":
        checks["format_json"] = m["format_json"]
    elif fmt:
        checks[f"format_{fmt}"] = False  # unknown format: fail loudly rather than silently pass
    if "contains" in expect:
        checks["contains"] = m["contains"]
    if "regex" in expect:
        checks["regex"] = m["regex"]
    if "min_words" in expect:
        checks["min_words"] = m["min_words"]
    if "max_words" in expect:
        checks["max_words"] = m["max_words"]
    if not expect.get("allow_truncated", False):
        checks["not_truncated"] = not truncated
    if not checks:
        # An item with only allow_truncated:true would otherwise gate on nothing, and all({})
        # is True - so every such item scores a free pass.
        checks["non_empty"] = bool(completion.strip())
    passed = all(checks.values())
    return checks, passed


# -- gating ---------------------------------------------------------------------


def apply_gate(pass_rate: float, threshold: float, baseline: dict[str, Any] | None, tolerance: float) -> tuple[bool, list[str]]:
    """The regression gate: absolute threshold, plus (with a baseline) no drop beyond ``tolerance``."""
    reasons: list[str] = []
    ok = True
    if pass_rate < threshold - 1e-9:
        ok = False
        reasons.append(f"pass_rate {pass_rate:.2f} is below the threshold {threshold:.2f}")
    if baseline:
        raw = baseline.get("pass_rate")
        if raw is None:
            # `or 0.0` used to turn a missing field into a baseline of zero, which nothing can
            # fall below - the regression half of the gate quietly became a no-op.
            ok = False
            reasons.append("baseline summary has no pass_rate, so the regression comparison cannot be made")
        else:
            base_rate = float(raw)
            if pass_rate < base_rate - tolerance - 1e-9:
                ok = False
                reasons.append(f"regression: pass_rate {pass_rate:.2f} dropped below the baseline {base_rate:.2f} (tolerance {tolerance:.2f})")
    return ok, reasons


def gate_passed(run_dir: str | Path) -> tuple[bool, list[str]]:
    """The brew loop's entry point: read a run's ``eval_summary.json`` and return ``(gate, reasons)``.

    The gate is ``False`` (with a reason) when the run has not been evaluated or the
    summary is unreadable, so a loop can never mistake "no eval yet" for "passed".
    """
    path = Path(run_dir) / "eval_summary.json"
    if not path.exists():
        return False, [f"no eval_summary.json in {run_dir} - run eval first"]
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, [f"eval_summary.json is unreadable: {exc}"]
    return bool(summary.get("gate", False)), list(summary.get("gate_reasons", []))


# -- failure clustering (the brew loop's diagnosis step) ------------------------


FAILURE_CATEGORIES = ("format", "instruction", "truncation", "repetition", "length_drift", "quality", "other")


def _excerpt(value: Any, limit: int = 160) -> str:
    if isinstance(value, list):  # a messages list -> readable text
        value = " | ".join(str(m.get("content", "")) for m in value if isinstance(m, dict))
    text = " ".join(str(value or "").split())
    return text[:limit] + ("…" if len(text) > limit else "")


def cluster_failures(rows: list[dict[str, Any]], judgments: list[dict[str, Any]] | None = None, *, repetition_limit: float = 0.3, drift_limit: float = 0.5, quality_threshold: int = 4, max_examples: int = 3) -> dict[str, Any]:
    """Cluster eval failures into fixed categories with examples.

    ``rows`` are ``eval.jsonl`` rows (``checks`` + metrics); ``judgments`` are ``ai_judge``
    verdicts (``{index, score, reason}``). Pure and deterministic for the same input: every
    failed check, degenerate metric and low rubric score lands in a ``FAILURE_CATEGORIES``
    bucket with a short free-text reason. Returns ``{categories: {name: {count, examples}},
    n_rows, n_failed}``. The brew loop feeds this to targeted data generation (P2.2).
    """
    buckets: dict[str, list[dict[str, Any]]] = {c: [] for c in FAILURE_CATEGORIES}

    def add(cat: str, row: dict[str, Any], reason: str) -> None:
        buckets[cat].append({"index": row.get("index"), "prompt": _excerpt(row.get("prompt")), "completion": _excerpt(row.get("completion")), "reason": reason})

    for r in rows:
        checks = r.get("checks") or {}
        matched: list[tuple[str, str]] = []
        if checks.get("format_json") is False:
            matched.append(("format", "expected JSON, got unparseable output"))
        if any(checks.get(k) is False for k in ("contains", "regex", "min_words", "max_words")):
            matched.append(("instruction", "missed a declared expectation (contains/regex/word bounds)"))
        if checks.get("not_truncated") is False:
            matched.append(("truncation", "hit max_new_tokens before finishing"))
        if (r.get("repetition") or 0) >= repetition_limit:
            matched.append(("repetition", f"repetition rate {r.get('repetition'):.2f}"))
        drift = r.get("length_drift")
        if drift is not None and drift >= drift_limit:
            matched.append(("length_drift", f"length drift {drift:.2f} from target/reference"))
        if not r.get("passed", True) and not matched:
            matched.append(("other", "failed with no recognised signal"))
        for cat, reason in matched:
            add(cat, r, reason)

    if judgments:
        by_index = {r.get("index"): r for r in rows}
        for j in judgments:
            score = j.get("score")
            if isinstance(score, (int, float)) and not isinstance(score, bool) and score < quality_threshold:
                r = by_index.get(j.get("index"), {})
                buckets["quality"].append({"index": j.get("index"), "prompt": _excerpt(r.get("prompt")), "completion": _excerpt(r.get("completion")), "reason": f"AI rubric score {score}/5: {j.get('reason', '')}".strip()})

    categories = {c: {"count": len(buckets[c]), "examples": buckets[c][:max_examples]} for c in FAILURE_CATEGORIES if buckets[c]}
    return {"categories": categories, "n_rows": len(rows), "n_failed": sum(1 for r in rows if not r.get("passed", True))}


# -- perplexity (needs torch) -----------------------------------------------------


def reference_perplexity(model: Any, tok: Any, reference: str, max_tokens: int = 512) -> float | None:
    """Perplexity of a reference answer under the model (None when the reference is too short)."""
    import torch

    ids = tok(reference, add_special_tokens=False)["input_ids"][:max_tokens]
    if len(ids) < 2:
        return None
    input_ids = torch.tensor([ids], device=next(model.parameters()).device)
    with torch.no_grad():
        logits = model(input_ids).logits.float()
    log_probs = torch.log_softmax(logits, dim=-1)
    target = input_ids[:, 1:]
    token_lp = log_probs[:, :-1].gather(2, target.unsqueeze(2)).squeeze(2)
    return math.exp(-float(token_lp.mean().item()))


# -- the harness --------------------------------------------------------------------


def summarize(suite_name: str, job_id: str, rows: list[dict[str, Any]], perplexities: list[float], threshold: float, baseline: dict[str, Any] | None, tolerance: float) -> dict[str, Any]:
    n = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    pass_rate = passed / n if n else 0.0
    json_rows = [r for r in rows if (r.get("expect") or {}).get("format") == "json"]
    # Items that failed *only* because the answer hit max_new_tokens. They are a different
    # problem from a wrong answer: the model may be fine and the budget too small, so they
    # must be visible in the summary instead of hiding inside the pass rate.
    truncated_only = [
        r for r in rows
        if not r["passed"]
        and r.get("checks", {}).get("not_truncated") is False
        and all(v is not False for k, v in (r.get("checks") or {}).items() if k != "not_truncated")
    ]
    metrics: dict[str, Any] = {
        "mean_words": round(sum(r["words"] for r in rows) / n, 1) if n else 0.0,
        "mean_repetition": round(sum(r["repetition"] for r in rows) / n, 4) if n else 0.0,
        "truncated": sum(1 for r in rows if r["truncated"]),
    }
    if truncated_only:
        metrics["failed_only_on_truncation"] = len(truncated_only)
        metrics["truncated_prompts"] = [_excerpt(r.get("prompt")) for r in truncated_only][:5]
    if json_rows:
        metrics["json_format_rate"] = round(sum(1 for r in json_rows if r["checks"].get("format_json")) / len(json_rows), 3)
    drifts = [r["length_drift"] for r in rows if r.get("length_drift") is not None]
    metrics["mean_length_drift"] = round(sum(drifts) / len(drifts), 3) if drifts else None
    metrics["clean_stop_rate"] = round((n - metrics["truncated"]) / n, 3) if n else None
    ppl_summary = None
    if perplexities:
        ppl_summary = {"n": len(perplexities), "mean": round(sum(perplexities) / len(perplexities), 3)}
        if baseline and (baseline.get("perplexity") or {}).get("mean"):
            ppl_summary["baseline_mean"] = baseline["perplexity"]["mean"]
            ppl_summary["delta"] = round(ppl_summary["mean"] - baseline["perplexity"]["mean"], 3)
    gate_ok, reasons = apply_gate(pass_rate, threshold, baseline, tolerance)
    if truncated_only and not gate_ok:
        # Say so in the gate reasons: a run that failed only because the token budget was too
        # small should not read like a model-quality regression.
        reasons = list(reasons) + [
            f"{len(truncated_only)} of {n} item(s) failed only because the answer hit max_new_tokens "
            f"(raise max_new_tokens, or set expect.allow_truncated, before reading this as a quality problem)"
        ]
    return {
        "suite": suite_name,
        "job_id": job_id,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n": n,
        "passed": passed,
        "pass_rate": round(pass_rate, 4),
        "metrics": metrics,
        "perplexity": ppl_summary,
        "threshold": threshold,
        "tolerance": tolerance,
        "baseline": {"job_id": baseline.get("job_id"), "pass_rate": baseline.get("pass_rate")} if baseline else None,
        "gate": gate_ok,
        "gate_reasons": reasons,
    }


def _vllm_answers(run_dir: Path, job: Any, info: Any, tok: Any, items: list[Any], fmt: dict[str, Any], sampling: dict[str, Any], stop: Any, thinking: bool, max_new_tokens: int | None = None) -> list[dict[str, Any]]:
    """All suite prompts in one batched vLLM call (per-item max_new_tokens kept)."""
    from brewery_ai.train import vllm_backend

    texts = []
    limits = []
    for item in items:
        messages = item.get("messages")
        if not messages:
            messages = ([{"role": "system", "content": item["system"]}] if item.get("system") else []) + [{"role": "user", "content": item["prompt"]}]
        messages = [m for m in messages if m.get("role") in ("system", "user", "assistant")]
        while messages and messages[-1].get("role") == "assistant":
            messages = messages[:-1]
        kwargs: dict[str, Any] = {}
        if fmt.get("thinking_flag"):
            kwargs[fmt["thinking_flag"]] = thinking
        texts.append(tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kwargs))
        limits.append(int(max_new_tokens or item.get("max_new_tokens") or 256))
    final = run_dir / "final"
    is_adapter = job.method != "full"
    adapter = str(final) if is_adapter else None
    base_id = info.id
    if is_adapter:
        from brewery_ai.train.runner import resolve_start

        base_id = resolve_start(job, run_dir, info) or info.id
    else:
        # A full fine-tune's weights live in final/, not at the base model id.
        base_id = str(final)
    llm = vllm_backend.make_llm(base_id, adapter_path=adapter, max_lora_rank=job.lora.rank if job.lora else 16, trust_remote_code=bool(getattr(getattr(info, "profile", None), "loading", {}).get("trust_remote_code")))
    return vllm_backend.generate_batch_details(base_id, texts, adapter_path=adapter, sampling=sampling, max_new_tokens=limits, stop_token_ids=stop, llm=llm) or []


def run_eval(
    run_dir: str | Path,
    suite_path: str | Path,
    out: str | Path = "eval.jsonl",
    summary_out: str | Path = "eval_summary.json",
    *,
    baseline: str | Path | dict[str, Any] | None = None,
    threshold: float = 0.8,
    tolerance: float = 0.0,
    thinking: bool = False,
    max_items: int | None = None,
    max_new_tokens: int | None = None,
) -> dict[str, Any]:
    """Answer every suite prompt with the finished run, score the answers, write the gate."""
    import torch

    from brewery_ai.train import model as tmodel
    from brewery_ai.train.infer import load_finetuned, load_run_tokenizer

    run_dir = Path(run_dir)
    job = TrainJob.load(run_dir / "job.yaml")
    if job.modality != "text":
        raise ValueError("eval suites currently support text models only; image runs are reviewed through the preview gallery")
    sp = Path(suite_path)
    if not sp.is_absolute():
        inside = run_dir / sp
        if inside.exists():
            sp = inside
        elif not sp.exists():
            raise FileNotFoundError(f"eval suite {suite_path} not found in the run folder ({inside}) or relative to the current directory")
    suite = load_suite(sp)  # relative suite names resolve inside the run folder, like --out/--summary/--baseline
    if max_items is not None and max_items < 0:
        raise ValueError("max_items must be non-negative")
    items = suite["items"] if max_items is None else suite["items"][:max_items]

    baseline_summary: dict[str, Any] | None = None
    if isinstance(baseline, dict):
        baseline_summary = baseline
    elif baseline:
        baseline_path = Path(baseline)
        if not baseline_path.is_absolute():
            baseline_path = run_dir / baseline_path
        baseline_summary = json.loads(baseline_path.read_text(encoding="utf-8"))

    use_vllm = False
    if os.environ.get("BREWERY_VLLM") == "1":
        from brewery_ai.train import vllm_backend

        if vllm_backend.vllm_available():
            use_vllm = True
        else:
            log.warning("vLLM is not installed; falling back to transformers generation")

    if use_vllm:
        _job, info, tok = load_run_tokenizer(run_dir)
        model = None
        device = None
    else:
        _job, info, tok, model, _is_adapter = load_finetuned(run_dir)
        device = next(model.parameters()).device
    sampling = info.sampling("thinking" if thinking else "default")
    stop = tmodel.stop_token_ids(tok, info)
    fmt = info.chat_format_dict()

    vllm_answers: list[dict[str, Any]] | None = None
    if use_vllm:
        vllm_answers = _vllm_answers(run_dir, job, info, tok, items, fmt, sampling, stop, thinking, max_new_tokens=max_new_tokens)
        if len(vllm_answers) != len(items):
            raise RuntimeError(f"vLLM returned {len(vllm_answers)} answers for {len(items)} prompts")

    rows: list[dict[str, Any]] = []
    perplexities: list[float] = []
    vllm_perplexity_warning = False
    for idx, item in enumerate(items):
        messages = item.get("messages")
        if not messages:
            messages = ([{"role": "system", "content": item["system"]}] if item.get("system") else []) + [{"role": "user", "content": item["prompt"]}]
        messages = [m for m in messages if m.get("role") in ("system", "user", "assistant")]
        while messages and messages[-1].get("role") == "assistant":  # never continue from an assistant turn
            messages = messages[:-1]
        max_new = max_new_tokens or int(item.get("max_new_tokens") or 256)
        kwargs: dict[str, Any] = {}
        if fmt.get("thinking_flag"):
            kwargs[fmt["thinking_flag"]] = thinking
        if vllm_answers is not None:
            detail = vllm_answers[idx]
            completion = str(detail.get("text", ""))
            finish_reason = detail.get("finish_reason")
            token_count = detail.get("token_count")
            truncated = finish_reason == "length" or (finish_reason is None and token_count is not None and int(token_count) >= max_new)
            finish_reason = finish_reason or ("length" if truncated else "eos")
        else:
            assert model is not None
            enc = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", **kwargs)
            enc = {k: v.to(device) for k, v in enc.items()}
            n_prompt = enc["input_ids"].shape[1]
            with torch.no_grad():
                out_ids = model.generate(**enc, max_new_tokens=max_new, do_sample=True, eos_token_id=stop, pad_token_id=tok.pad_token_id, **sampling)
            seq = out_ids[0]
            completion = tok.decode(seq[n_prompt:], skip_special_tokens=True).strip()
            truncated = (seq.shape[0] - n_prompt) >= max_new
            finish_reason = "length" if truncated else "eos"
        expect = item.get("expect")
        reference = item.get("reference")
        metrics = completion_metrics(completion, reference=reference, expect=expect, truncated=truncated)
        checks, passed = evaluate_completion(completion, expect, truncated)
        row: dict[str, Any] = {
            "index": idx,
            "prompt": item.get("prompt", messages),
            "completion": completion,
            "words": metrics["words"],
            "repetition": metrics["repetition"],
            "truncated": truncated,
            "finish_reason": finish_reason,
            "length_ratio": metrics["length_ratio"],
            "length_drift": metrics["length_drift"],
            "expect": expect or None,
            "checks": checks,
            "passed": passed,
        }
        if reference:
            if model is None:
                if not vllm_perplexity_warning:
                    log.warning("reference perplexity is skipped in vLLM mode")
                    vllm_perplexity_warning = True
            else:
                ppl = reference_perplexity(model, tok, str(reference))
                if ppl is not None:
                    row["perplexity"] = round(ppl, 3)
                    perplexities.append(ppl)
        rows.append(row)

    summary = summarize(suite["name"], job.job_id, rows, perplexities, threshold, baseline_summary, tolerance)
    summary["suite_items"] = len(suite["items"])
    summary["items_truncated"] = len(items) < len(suite["items"])

    out_path = Path(out)
    if not out_path.is_absolute():
        out_path = run_dir / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary_path = Path(summary_out)
    if not summary_path.is_absolute():
        summary_path = run_dir / summary_path
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def main_eval(
    run_dir: str,
    suite: str,
    out: str = "eval.jsonl",
    summary_out: str = "eval_summary.json",
    *,
    baseline: str | None = None,
    threshold: float = 0.8,
    tolerance: float = 0.0,
    thinking: bool = False,
    max_items: int | None = None,
    max_new_tokens: int | None = None,
) -> int:
    try:
        summary = run_eval(run_dir, suite, out, summary_out, baseline=baseline, threshold=threshold, tolerance=tolerance, thinking=thinking, max_items=max_items, max_new_tokens=max_new_tokens)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 1
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["gate"] else 2
 
 
def _fmt(value: Any) -> str: 
    if value is None: 
        return "-" 
    if isinstance(value, float): 
        return f"{value:.4g}" 
    return str(value) 
 
 
def render_report(summary: dict[str, Any], rows: list[dict[str, Any]] | None = None) -> str: 
    """Markdown report of an eval summary (and optionally the per-item rows).""" 
    lines: list[str] = [] 
    lines.append(f"# Eval report: {summary.get('suite', '?')} ({summary.get('job_id', '?')})") 
    lines.append("") 
    verdict = "PASS" if summary.get("gate") else "FAIL" 
    lines.append(f"**Gate:** {verdict}") 
    lines.append(f"**Passed:** {summary.get('passed', 0)}/{summary.get('n', 0)} ({float(summary.get('pass_rate', 0.0)) * 100:.1f}%)") 
    lines.append(f"**Threshold:** {summary.get('threshold')}") 
    if summary.get("created"): 
        lines.append(f"**Created:** {summary['created']}") 
    lines.append("") 
    metrics = summary.get("metrics") or {} 
    if metrics: 
        lines.append("## Metrics") 
        lines.append("") 
        lines.append("| Metric | Value |") 
        lines.append("|---|---|") 
        for key, value in metrics.items(): 
            lines.append(f"| {key} | {_fmt(value)} |") 
        lines.append("") 
    ppl = summary.get("perplexity") 
    if ppl: 
        lines.append("## Perplexity") 
        lines.append("") 
        lines.append("| n | mean | baseline | delta |") 
        lines.append("|---|---|---|---|") 
        lines.append(f"| {ppl.get('n')} | {ppl.get('mean')} | {_fmt(ppl.get('baseline_mean'))} | {_fmt(ppl.get('delta'))} |") 
        lines.append("") 
    reasons = summary.get("gate_reasons") or [] 
    if reasons: 
        lines.append("## Gate reasons") 
        lines.append("") 
        for reason in reasons: 
            lines.append(f"- {reason}") 
        lines.append("") 
    if rows: 
        failed = [r for r in rows if not r.get("passed", True)] 
        lines.append("## Failures") 
        lines.append("") 
        if not failed: 
            lines.append("No failed items.") 
        else: 
            lines.append("| # | Prompt | Completion | Failed checks |") 
            lines.append("|---|---|---|---|") 
            for r in failed[:20]: 
                prompt = _excerpt(r.get('prompt', ''), 60).replace('|', '\\|').replace(chr(10), ' ') 
                completion = _excerpt(r.get('completion', ''), 80).replace('|', '\\|').replace(chr(10), ' ') 
                bad = ", ".join(k for k, v in (r.get("checks") or {}).items() if not v) 
                lines.append(f"| {r.get('index', '')} | {prompt} | {completion} | {bad} |") 
        lines.append("") 
    return chr(10).join(lines).rstrip() + chr(10) 
 
 
def write_report(run_dir: str | Path, summary_path: str | Path = "eval_summary.json", rows_path: str | Path = "eval.jsonl", out: str | Path = "eval_report.md") -> Path: 
    """Render the markdown report of an eval run from eval_summary.json (+ eval.jsonl when present).""" 
    run_dir = Path(run_dir) 
    sp = Path(summary_path) 
    if not sp.is_absolute(): 
        sp = run_dir / sp 
    summary = json.loads(sp.read_text(encoding="utf-8")) 
    rows: list[dict[str, Any]] | None = None 
    rp = Path(rows_path) 
    if not rp.is_absolute(): 
        rp = run_dir / rp 
    if rp.exists(): 
        rows = [] 
        for line in rp.read_text(encoding="utf-8").splitlines(): 
            line = line.strip() 
            if not line: 
                continue 
            try: 
                rows.append(json.loads(line)) 
            except ValueError: 
                continue 
    out_path = Path(out) 
    if not out_path.is_absolute(): 
        out_path = run_dir / out_path 
    out_path.write_text(render_report(summary, rows), encoding="utf-8") 
    return out_path 
