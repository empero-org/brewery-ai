"""Dataset curation: dedupe, filter and quality flags over ETF records.

`stats.compute_stats` counts exact duplicates; this is the actionable half - remove duplicates,
apply length/substring/regex filters and flag quality problems (repetition, empty answers,
outliers) before training. All functions are pure (records in, kept records + report out);
the CLI writes the files.
"""

from __future__ import annotations

import heapq
import math
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Any

from brewery_ai.etf.schema import record_fingerprint, record_kind

_NGRAM = 4


def _text_of(record: dict[str, Any]) -> str:
    """The record's trainable text (every kind), for near-duplicate keys and length filters."""
    kind = record_kind(record)
    if kind == "trace":
        parts = [str(m.get("content") or "") + "\n" + str(m.get("reasoning") or "") for m in record.get("messages", [])]
        for key in ("chosen", "rejected"):
            value = record.get(key)
            if isinstance(value, str):
                parts.append(value)
        return "\n".join(parts)
    if kind == "image":
        captions = record.get("captions")
        if not captions and record.get("caption"):
            captions = [record["caption"]]
        if isinstance(captions, str):
            return captions
        return "\n".join(str(c) for c in (captions or []))
    if kind == "image_edit":
        return str(record.get("caption") or record.get("instruction") or "")
    if kind == "completion":
        return str(record.get("completion") or "")
    if kind == "embedding":
        return str(record.get("anchor") or "")
    return str(record.get("text") or "")


def _trainable_text(record: dict[str, Any]) -> str:
    """The assistant/completion text that training actually learns from."""
    if record_kind(record) == "trace":
        parts: list[str] = []
        for message in record.get("messages", []):
            if message.get("role") == "assistant":
                parts.append(str(message.get("content") or "") + "\n" + str(message.get("reasoning") or ""))
        for key in ("chosen", "rejected"):
            value = record.get(key)
            if isinstance(value, str):
                parts.append(value)
        return "\n".join(parts)
    return _text_of(record)


def normalize_text(text: str) -> str:
    """Near-duplicate key: lowercase, collapse whitespace, drop punctuation."""
    text = re.sub(r"\s+", " ", text.lower()).strip()
    return re.sub(r"[^\w\s]", "", text)


def dedupe(records: Iterable[dict[str, Any]], *, near: bool = False) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Drop duplicate records (first occurrence wins).

    Exact mode compares schema fingerprints (trainable content, ignoring id/meta); ``near=True``
    additionally collapses records whose normalized text matches an already-kept record.
    """
    kept: list[dict[str, Any]] = []
    seen_fp: set[str] = set()
    seen_text: set[str] = set()
    exact = near_dups = 0
    for record in records:
        fp = record_fingerprint(record)
        if fp in seen_fp:
            exact += 1
            continue
        if near:
            norm = normalize_text(_text_of(record))
            if norm and norm in seen_text:
                near_dups += 1
                continue
            if norm:
                seen_text.add(norm)
        seen_fp.add(fp)
        kept.append(record)
    return kept, {"exact_duplicates": exact, "near_duplicates": near_dups}


def filter_records(
    records: Iterable[dict[str, Any]],
    *,
    min_chars: int = 1,
    max_chars: int | None = None,
    contains: str | None = None,
    exclude: str | None = None,
    regex: str | None = None,
) -> tuple[list[dict[str, Any]], Counter]:
    """Keep records passing every rule; return (kept, drop-reason counts)."""
    rx = re.compile(regex) if regex else None
    kept: list[dict[str, Any]] = []
    dropped: Counter = Counter()
    for record in records:
        text = _trainable_text(record)
        low = text.lower()
        if rx is not None and not rx.search(text):
            dropped["regex_mismatch"] += 1
        elif contains and contains.lower() not in low:
            dropped["missing_contains"] += 1
        elif exclude and exclude.lower() in low:
            dropped["matches_exclude"] += 1
        elif len(text) < min_chars:
            dropped["too_short"] += 1
        elif max_chars is not None and len(text) > max_chars:
            dropped["too_long"] += 1
        else:
            kept.append(record)
    return kept, dropped


def repetition_score(text: str, n: int = _NGRAM) -> float:
    """Share of n-grams that repeat - above ~0.5 usually means degenerate output."""
    words = normalize_text(text).split()
    if len(words) < n * 2:
        return 0.0
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    counts = Counter(grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / len(grams)


def quality_report(records: Iterable[dict[str, Any]], *, min_chars: int = 8, repetition_limit: float = 0.5) -> dict[str, Any]:
    """Flag quality problems per record and summarize them (read-only)."""
    flags: Counter = Counter()
    seen_fp: set[str] = set()
    seen_text: set[str] = set()
    examples: list[dict[str, Any]] = []
    total = 0
    for record in records:
        total += 1
        text = _trainable_text(record)
        norm = normalize_text(_text_of(record))
        fp = record_fingerprint(record)
        record_flags: list[str] = []
        if fp in seen_fp:
            record_flags.append("exact_duplicate")
        elif norm and norm in seen_text:
            record_flags.append("near_duplicate")
        seen_fp.add(fp)
        if norm:
            seen_text.add(norm)
        if record_kind(record) == "trace":
            if not text.strip():
                record_flags.append("empty_assistant")
        elif not text.strip():
            record_flags.append("empty_content")
        if len(text.strip()) < min_chars:
            record_flags.append("too_short")
        if repetition_score(text) > repetition_limit:
            record_flags.append("repetitive")
        for flag in record_flags:
            flags[flag] += 1
        if record_flags and len(examples) < 10:
            examples.append({"index": total - 1, "flags": record_flags, "preview": text[:80]})
    return {"records": total, "flags": dict(flags.most_common()), "flagged_examples": examples}


def _record_flags(record: dict[str, Any], *, min_chars: int = 8, repetition_limit: float = 0.5) -> list[str]:
    """Per-record quality flags without duplicate tracking (selection handles duplicates separately)."""
    text = _trainable_text(record)
    flags: list[str] = []
    if record_kind(record) == "trace":
        if not text.strip():
            flags.append("empty_assistant")
    elif not text.strip():
        flags.append("empty_content")
    if len(text.strip()) < min_chars:
        flags.append("too_short")
    if repetition_score(text) > repetition_limit:
        flags.append("repetitive")
    return flags


def heuristic_score(record: dict[str, Any], *, min_chars: int = 8, repetition_limit: float = 0.5) -> float:
    """Cheap quality score in [0, 1]; higher means more useful training data."""
    flags = _record_flags(record, min_chars=min_chars, repetition_limit=repetition_limit)
    if "empty_assistant" in flags or "empty_content" in flags:
        return 0.0
    score = 1.0
    if "too_short" in flags:
        score -= 0.75
    if "repetitive" in flags:
        score -= 0.65
    return max(0.0, score)


def _diversity_tokens(record: dict[str, Any]) -> set[str]:
    words = re.findall(r"[a-z0-9]+", normalize_text(_text_of(record)))
    return {word for word in words if len(word) >= 3}


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def select_records(
    records: Iterable[dict[str, Any]],
    *,
    keep_fraction: float = 0.5,
    top_k: int | None = None,
    min_score: float | None = None,
    loss_scorer: Callable[[dict[str, Any], int], float] | None = None,
    diversity_weight: float = 0.2,
    seed: int = 42,
    min_chars: int = 8,
    repetition_limit: float = 0.5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select the most useful records by quality, optional student loss, and diversity.

    ``loss_scorer(record, index)`` can supply a model loss (higher = harder/more useful).
    Selection is deterministic; exact ties are broken by the seeded tie key.
    """
    if not 0.0 <= keep_fraction <= 1.0:
        raise ValueError("keep_fraction must be in [0, 1]")
    if top_k is not None and top_k < 0:
        raise ValueError("top_k must be >= 0")
    if diversity_weight < 0.0:
        raise ValueError("diversity_weight must be >= 0")
    items = list(records)
    tie_rng = random.Random(seed)
    candidates: list[dict[str, Any]] = []
    for index, record in enumerate(items):
        quality = heuristic_score(record, min_chars=min_chars, repetition_limit=repetition_limit)
        loss = None
        if loss_scorer is not None:
            raw = float(loss_scorer(record, index))
            if not math.isfinite(raw):
                raw = 0.0
            loss = max(0.0, raw)
        score = quality + (0.5 * (loss / (1.0 + loss)) if loss is not None else 0.0)
        candidates.append({
            "index": index,
            "record": record,
            "quality": quality,
            "loss": loss,
            "base_score": score,
            "tokens": _diversity_tokens(record),
            "max_overlap": 0.0,
            "adjusted": score,
            "tie": tie_rng.random(),
        })

    target = top_k if top_k is not None else int(round(len(candidates) * keep_fraction))
    target = max(0, min(target, len(candidates)))
    by_index = {candidate["index"]: candidate for candidate in candidates}
    heap: list[tuple[float, float, int]] = []
    for candidate in candidates:
        if min_score is None or candidate["adjusted"] >= min_score:
            heap.append((-candidate["adjusted"], candidate["tie"], candidate["index"]))
    heapq.heapify(heap)
    selected: list[dict[str, Any]] = []
    selected_indices: set[int] = set()
    while heap and len(selected) < target:
        neg_adjusted, _tie, index = heapq.heappop(heap)
        if index in selected_indices:
            continue
        candidate = by_index[index]
        if abs((-neg_adjusted) - candidate["adjusted"]) > 1e-12:
            continue
        if min_score is not None and candidate["adjusted"] < min_score:
            continue
        best = dict(candidate)
        best["adjusted_score"] = round(candidate["adjusted"], 6)
        selected.append(best)
        selected_indices.add(index)
        if diversity_weight <= 0.0:
            continue
        for other in candidates:
            if other["index"] in selected_indices:
                continue
            overlap = _jaccard(other["tokens"], candidate["tokens"])
            if overlap > other["max_overlap"]:
                other["max_overlap"] = overlap
                other["adjusted"] = other["base_score"] - diversity_weight * overlap
                if min_score is None or other["adjusted"] >= min_score:
                    heapq.heappush(heap, (-other["adjusted"], other["tie"], other["index"]))

    selected.sort(key=lambda item: item["index"])
    kept = [item["record"] for item in selected]
    scores = [item["base_score"] for item in candidates]
    report: dict[str, Any] = {
        "input": len(items),
        "kept": len(kept),
        "dropped": len(items) - len(kept),
        "selected_indices": [item["index"] for item in selected],
        "policy": {
            "keep_fraction": keep_fraction,
            "top_k": top_k,
            "min_score": min_score,
            "diversity_weight": diversity_weight,
            "seed": seed,
            "min_chars": min_chars,
            "repetition_limit": repetition_limit,
            "loss_scorer": bool(loss_scorer),
        },
        "score_summary": {
            "min": round(min(scores), 6) if scores else None,
            "max": round(max(scores), 6) if scores else None,
            "mean": round(sum(scores) / len(scores), 6) if scores else None,
        },
    }
    return kept, report


def curate_records(
    records: Iterable[dict[str, Any]],
    *,
    near: bool = False,
    min_chars: int = 1,
    max_chars: int | None = None,
    keep_fraction: float = 0.5,
    top_k: int | None = None,
    min_score: float | None = None,
    loss_scorer: Callable[[dict[str, Any], int], float] | None = None,
    diversity_weight: float = 0.2,
    seed: int = 42,
    regenerate: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
    max_regenerations: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Closed-loop curation: dedupe, filter, optionally regenerate weak records, then select."""
    items = list(records)
    deduped, dedupe_stats = dedupe(items, near=near)
    filtered, dropped = filter_records(deduped, min_chars=min_chars, max_chars=max_chars)
    regenerated = 0
    if regenerate is not None and max_regenerations > 0:
        rebuilt: list[dict[str, Any]] = []
        for record in filtered:
            if regenerated < max_regenerations and heuristic_score(record, min_chars=max(8, min_chars)) < 0.5:
                replacement = regenerate(record)
                if replacement is not None:
                    rebuilt.append(replacement)
                    regenerated += 1
                    continue
            rebuilt.append(record)
        filtered = rebuilt
    kept, selection = select_records(
        filtered,
        keep_fraction=keep_fraction,
        top_k=top_k,
        min_score=min_score,
        loss_scorer=loss_scorer,
        diversity_weight=diversity_weight,
        seed=seed,
        min_chars=max(8, min_chars),
    )
    report = {
        "input": len(items),
        "kept": len(kept),
        "dropped": len(items) - len(kept),
        "dedupe": dedupe_stats,
        "filter": {"dropped": dict(dropped)},
        "regenerated": regenerated,
        "selection": selection,
    }
    return kept, report