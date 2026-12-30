"""Data toolbox: length statistics, train/val splits and PII scrubbing for JSONL datasets. 
 
All three work on the JSONL files Brewery reads (chat rows, preference pairs, plain text 
rows) and never need a GPU. brewery data stats reports length percentiles and a token 
budget; brewery data split writes a deterministic train/val pair; brewery data scrub 
redacts e-mails, phone numbers, IP addresses and card-like numbers. 
""" 
 
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

EMAIL_RE = re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')
IP_RE = re.compile(r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b') 
CARD_RE = re.compile(r'\b(?:[0-9][ -]*?){13,16}\b') 
PHONE_RE = re.compile(r'(?<!\w)(?:\+[0-9]{1,3}[\s.-]?)?(?:\([0-9]{2,4}\)|[0-9]{2,4})[\s.-]?[0-9]{3,4}(?:[\s.-]?[0-9]{3,4})?(?!\w)') 
 
# Order matters: e-mails, IPs and card numbers first so the phone pattern never eats them. 
SCRUBBERS = ( 
    ("email", EMAIL_RE, "[email]"), 
    ("ip", IP_RE, "[ip]"), 
    ("card", CARD_RE, "[card]"), 
    ("phone", PHONE_RE, "[phone]"), 
) 
TEXT_KEYS = ("prompt", "chosen", "rejected", "text", "instruction", "input", "output", "completion", "question", "answer", "system", "anchor", "positive", "negative") 
 
 
def read_rows(path: str | Path) -> list[dict[str, Any]]: 
    """Rows of a JSONL file (blank and broken lines are skipped).""" 
    rows: list[dict[str, Any]] = [] 
    with open(path, encoding="utf-8") as fh: 
        for line in fh: 
            line = line.strip() 
            if not line: 
                continue 
            try: 
                row = json.loads(line) 
            except ValueError: 
                continue 
            if isinstance(row, dict): 
                rows.append(row) 
    return rows 
 
 
def write_rows(rows: list[dict[str, Any]], path: str | Path) -> Path: 
    """Write rows as JSONL, one object per line.""" 
    target = Path(path) 
    target.parent.mkdir(parents=True, exist_ok=True) 
    with open(target, "w", encoding="utf-8") as fh: 
        for row in rows: 
            fh.write(json.dumps(row, ensure_ascii=False) + chr(10)) 
    return target 
 
 
def row_texts(row: dict[str, Any]) -> list[str]: 
    """Every human-readable string in a row (chat messages and the common text fields).""" 
    out: list[str] = [] 
    msgs = row.get("messages") 
    if isinstance(msgs, list): 
        for msg in msgs: 
            if isinstance(msg, dict) and isinstance(msg.get("content"), str): 
                out.append(msg["content"]) 
    for key in TEXT_KEYS: 
        value = row.get(key) 
        if isinstance(value, str): 
            out.append(value) 
    return out 
 
 
def estimate_tokens(text: str, tokenizer: Any = None) -> int: 
    """Token count from the tokenizer when there is one, else the four-chars-per-token rule.""" 
    if tokenizer is not None: 
        try: 
            return len(tokenizer(text, add_special_tokens=False)["input_ids"]) 
        except Exception: 
            pass 
    return max(1, (len(text) + 3) // 4) 
 
 
def percentile(values: Sequence[float], p: float) -> float: 
    """Linear-interpolated percentile (p between 0 and 100).""" 
    if not values: 
        return 0.0  
    vals = sorted(float(v) for v in values) 
    k = (len(vals) - 1) * max(0.0, min(100.0, p)) / 100.0  
    lo = int(k) 
    hi = min(lo + 1, len(vals) - 1) 
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo) 
 
 
def length_stats(rows: list[dict[str, Any]], tokenizer: Any = None) -> dict[str, Any]: 
    """Length distribution of the row texts: percentiles in chars and tokens plus the token total.""" 
    chars: list[int] = [] 
    tokens: list[int] = [] 
    for row in rows: 
        text = chr(10).join(row_texts(row)) 
        chars.append(len(text)) 
        tokens.append(estimate_tokens(text, tokenizer) if text else 0) 
 
    def _pct(values: list[int]) -> dict[str, float]: 
        return {"p50": percentile(values, 50), "p90": percentile(values, 90), "p99": percentile(values, 99), "max": max(values) if values else 0} 
 
    total = sum(tokens) 
    return { 
        "rows": len(rows), 
        "chars": _pct(chars), 
        "tokens": _pct(tokens), 
        "total_tokens": total, 
        "mean_tokens": round(total / len(rows), 1) if rows else 0.0, 
    } 
 
 
def split_rows(rows: list[dict[str, Any]], val_frac: float = 0.05, seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]: 
    """Deterministic train/val split (seeded shuffle; at least one val row when possible).""" 
    import random
 
    if not rows: 
        return [], [] 
    if not 0 < val_frac < 1: 
        raise ValueError("val_frac must be between 0 and 1") 
    order = list(range(len(rows))) 
    random.Random(seed).shuffle(order) 
    n_val = max(1, int(round(len(rows) * val_frac))) 
    if n_val >= len(rows): 
        n_val = len(rows) - 1  
    val_idx = set(order[:n_val]) 
    train = [row for i, row in enumerate(rows) if i not in val_idx] 
    val = [row for i, row in enumerate(rows) if i in val_idx] 
    return train, val 
 
 
def scrub_text(text: str) -> tuple[str, dict[str, int]]: 
    """Redact e-mails, IPs, card-like and phone-like numbers; returns the text and the counts.""" 
    counts: dict[str, int] = {} 
    for name, pattern, replacement in SCRUBBERS: 
        text, n = pattern.subn(replacement, text) 
        if n: 
            counts[name] = counts.get(name, 0) + n 
    return text, counts 
 
 
def _scrub_value(value: Any, counts: dict[str, int]) -> Any: 
    if isinstance(value, str): 
        cleaned, found = scrub_text(value) 
        for name, n in found.items(): 
            counts[name] = counts.get(name, 0) + n 
        return cleaned 
    if isinstance(value, dict): 
        return {k: _scrub_value(v, counts) for k, v in value.items()} 
    if isinstance(value, list): 
        return [_scrub_value(v, counts) for v in value] 
    return value 
 
 
def scrub_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]: 
    """Scrub every string in every row; returns the new rows and the per-pattern counts.""" 
    counts: dict[str, int] = {} 
    cleaned = [_scrub_value(row, counts) for row in rows] 
    return cleaned, counts 
 
 
def scrub_file(src: str | Path, dst: str | Path) -> tuple[dict[str, int], int]: 
    """Scrub a JSONL file into dst; returns the per-pattern counts and the number of rows.""" 
    rows = read_rows(src) 
    cleaned, counts = scrub_rows(rows) 
    write_rows(cleaned, dst) 
    return counts, len(cleaned) 
