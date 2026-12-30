"""ETF files → tokenized torch datasets with loss masks (worker side)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from brewery_ai.etf.io import iter_records
from brewery_ai.etf.render import (
    IGNORE_INDEX,
    ChatFormat,
    PreferencePair,
    Renderer,
    RenderError,
    Sample,
    encode_all,
    encode_cpt,
    encode_preferences,
)

log = logging.getLogger(__name__)


class TokenizedDataset(torch.utils.data.Dataset):
    def __init__(self, samples: list[Sample]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict[str, list[int]]:
        s = self.samples[i]
        return {"input_ids": s.input_ids, "labels": s.labels}


class NoPadMaskCollator:
    """Drop an all-ones attention mask so the model takes its no-mask fast path.

    Quark's forward does `if not bool(attention_mask.all())` - a data-dependent Python bool that
    makes torch.compile skip the whole frame (and with it every nested layer). The check is cheap
    on the CPU side and outside the traced region.
    """

    def __init__(self, base):
        self.base = base

    def __call__(self, features):
        batch = self.base(features)
        mask = batch.get("attention_mask") if isinstance(batch, dict) else None
        if mask is not None and bool(mask.all()):
            batch["attention_mask"] = None
        return batch


class PadCollator:
    """Right-pads a batch; padding positions never contribute to the loss."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int | None = 8):
        self.pad_token_id = pad_token_id
        self.multiple = pad_to_multiple_of

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        longest = max(len(f["input_ids"]) for f in features)
        if self.multiple:
            longest = ((longest + self.multiple - 1) // self.multiple) * self.multiple
        ids, labels, mask = [], [], []
        for f in features:
            n = len(f["input_ids"])
            pad = longest - n
            ids.append(list(f["input_ids"]) + [self.pad_token_id] * pad)
            labels.append(list(f["labels"]) + [IGNORE_INDEX] * pad)
            mask.append([1] * n + [0] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


class PackedCollator:
    '''Concatenate a batch of samples into one flat row: no padding, no wasted tokens.

    Labels are kept per sample (prompt positions are already IGNORE_INDEX) and position ids
    restart at 0 for every sample, which is what the flash-attention varlen path uses to
    derive cu_seqlens and keep the samples from attending to each other. That is also why
    packing is only enabled with a flash-attention backend: sdpa would let the packed
    samples see each other. Mirrors transformers DataCollatorWithFlattening.
    '''

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        ids: list[int] = []
        labels: list[int] = []
        positions: list[int] = []
        for f in features:
            n = len(f["input_ids"])
            ids.extend(f["input_ids"])
            labels.extend(f["labels"])
            positions.extend(range(n))
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "labels": torch.tensor([labels], dtype=torch.long),
            "position_ids": torch.tensor([positions], dtype=torch.long),
        }



class PreferenceDataset(torch.utils.data.Dataset):
    def __init__(self, pairs: list[PreferencePair], ref: list[tuple[float, float]] | None = None):
        self.pairs = pairs
        self.ref = ref

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> dict[str, Any]:
        p = self.pairs[i]
        item: dict[str, Any] = {
            "chosen_input_ids": p.chosen_ids,
            "chosen_labels": p.chosen_labels,
            "rejected_input_ids": p.rejected_ids,
            "rejected_labels": p.rejected_labels,
            "input_ids": p.chosen_ids,  # lets length-grouped sampling work
        }
        if self.ref is not None:
            item["ref_chosen_logps"], item["ref_rejected_logps"] = self.ref[i]
        return item


class PreferenceCollator:
    """Stacks chosen then rejected sequences into one right-padded batch of size 2B."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int | None = 8):
        self.pad = PadCollator(pad_token_id, pad_to_multiple_of)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        rows = [{"input_ids": f["chosen_input_ids"], "labels": f["chosen_labels"]} for f in features]
        rows += [{"input_ids": f["rejected_input_ids"], "labels": f["rejected_labels"]} for f in features]
        batch = self.pad(rows)
        if "ref_chosen_logps" in features[0]:
            batch["ref_chosen_logps"] = torch.tensor([f["ref_chosen_logps"] for f in features], dtype=torch.float32)
            batch["ref_rejected_logps"] = torch.tensor([f["ref_rejected_logps"] for f in features], dtype=torch.float32)
        return batch


class KtoDataset(torch.utils.data.Dataset):
    """KTO: single labelled answers. ``labeled`` is ``[(Sample, good: bool)]``; ``ref`` optional reference log-probs."""

    def __init__(self, labeled: list[tuple[Sample, bool]], ref: list[float] | None = None):
        self.labeled = labeled
        self.ref = ref

    def __len__(self) -> int:
        return len(self.labeled)

    def __getitem__(self, i: int) -> dict[str, Any]:
        s, good = self.labeled[i]
        item: dict[str, Any] = {"input_ids": s.input_ids, "labels": s.labels, "kto_label": 1.0 if good else 0.0}
        if self.ref is not None:
            item["ref_logps"] = self.ref[i]
        return item


class KtoCollator:
    """Right-pads KTO samples and stacks the good/bad label + reference log-probs."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int | None = 8):
        self.pad = PadCollator(pad_token_id, pad_to_multiple_of)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch = self.pad(features)
        batch["kto_labels"] = torch.tensor([f["kto_label"] for f in features], dtype=torch.float32)
        if "ref_logps" in features[0]:
            batch["ref_logps"] = torch.tensor([f["ref_logps"] for f in features], dtype=torch.float32)
        return batch


def chat_format_for(model_info: Any, reasoning_mode: str = "auto") -> ChatFormat:
    fmt = ChatFormat.from_dict(model_info.chat_format_dict())
    if reasoning_mode == "drop":
        fmt = replace(fmt, reasoning="none")
    elif reasoning_mode == "inline":
        fmt = replace(fmt, reasoning="inline")
    elif reasoning_mode == "native" and fmt.reasoning != "native":
        raise ValueError(f"{model_info.id} has no native reasoning format; use 'inline' or 'drop'")
    return fmt


def _expand_repeats(path: str | Path):
    for record in iter_records(path):
        for _ in range(int(record.get("repeat", 1))):
            yield record


def _encode_kto(renderer: Renderer, records, seed: int) -> tuple[list[tuple[Sample, bool]], dict[str, int]]:
    """KTO: render each labelled answer into a sample and keep its good/bad label.

    A record without a label is skipped, never guessed: counting it as good would train the model toward an
    answer whose label was missing or unreadable.
    """
    samples: list[Sample] = []
    labels: list[bool] = []
    counts = {"records": 0, "samples": 0, "skipped_unlabelled": 0, "skipped_render": 0, "skipped_long": 0, "good": 0}
    for record in records:
        counts["records"] += 1
        if "label" not in record:
            counts["skipped_unlabelled"] += 1
            continue
        try:
            out = renderer.encode(record)
        except RenderError:
            counts["skipped_render"] += 1
            continue
        if not out:
            counts["skipped_long"] += 1
            continue
        good = bool(record["label"])
        counts["good"] += int(good)
        for sample in out:
            samples.append(sample)
            labels.append(good)
    order = list(range(len(samples)))
    random.Random(seed).shuffle(order)
    samples = [samples[i] for i in order]
    labels = [labels[i] for i in order]
    counts["samples"] = len(samples)
    counts["tokens"] = sum(x.num_tokens for x in samples)
    counts["trainable_tokens"] = sum(x.num_trainable for x in samples)
    return list(zip(samples, labels, strict=True)), counts


def _encode_grpo(renderer: Renderer, records, seed: int) -> tuple[list[Sample], dict[str, int]]:
    """GRPO: prompt-only samples (no target completion) - the trainer samples and verifies rollouts."""
    samples: list[Sample] = []
    counts = {"records": 0, "samples": 0, "skipped_render": 0, "skipped_long": 0}
    for record in records:
        counts["records"] += 1
        prompt = _prompt_messages(record)
        if not prompt:
            counts["skipped_long"] += 1
            continue
        try:
            text = renderer.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, **{**renderer.fmt.template_kwargs})
        except Exception:
            counts["skipped_render"] += 1
            continue
        ids = renderer.tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) > renderer.max_len:
            if renderer.overflow == "drop":
                counts["skipped_long"] += 1
                continue
            ids = ids[: renderer.max_len]
        sample = Sample(ids, [IGNORE_INDEX] * len(ids))  # no supervised tokens; the model generates
        samples.append(sample)
    random.Random(seed).shuffle(samples)
    counts["samples"] = len(samples)
    counts["tokens"] = sum(x.num_tokens for x in samples)
    return samples, counts


def _prompt_messages(record: dict[str, Any]) -> list[dict[str, Any]]:
    """All conversation turns up to the final assistant completion (GRPO generates that turn)."""
    msgs = list(record.get("messages", []))
    while msgs and msgs[-1].get("role") == "assistant":
        msgs.pop()
    return msgs or ([{"role": "user", "content": record["prompt"]}] if record.get("prompt") else [])


def build_samples(
    path: str | Path,
    tokenizer: Any,
    fmt: ChatFormat,
    max_len: int,
    overflow: str = "drop",
    seed: int = 42,
    objective: str = "sft",
) -> tuple[list[Any], dict[str, int]]:
    """Render an ETF file for the given objective (sft → masked samples, cpt → packed blocks, dpo → pairs)."""
    renderer = Renderer(tokenizer, fmt, max_len=max_len, overflow=overflow)
    if objective in ("dpo", "orpo", "rm"):  # all preference objectives run chosen/rejected pairs
        pairs, counts = encode_preferences(renderer, _expand_repeats(path))
        random.Random(seed).shuffle(pairs)
        counts["tokens"] = sum(p.num_tokens for p in pairs)
        return pairs, counts
    if objective == "kto":
        return _encode_kto(renderer, _expand_repeats(path), seed)
    if objective == "grpo":
        return _encode_grpo(renderer, _expand_repeats(path), seed)
    if objective == "cpt":
        records = list(_expand_repeats(path))
        random.Random(seed).shuffle(records)
        samples, counts = encode_cpt(renderer, records)
    else:
        samples, counts = encode_all(renderer, _expand_repeats(path))
        random.Random(seed).shuffle(samples)
    counts["trainable_tokens"] = sum(s.num_trainable for s in samples)
    counts["tokens"] = sum(s.num_tokens for s in samples)
    return samples, counts

RENDER_CACHE_VERSION = 2


def _file_sha256(path: Path) -> str:
    """Content hash of a data file, streamed so large files don't load into memory."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tokenizer_fingerprint(tokenizer: Any) -> str:
    """Fingerprint the tokenizer's content, not just its name: a revision with the same
    name_or_path but a different chat template, vocab or special tokens must invalidate."""
    h = hashlib.sha256()
    for part in (
        getattr(tokenizer, "name_or_path", ""),
        type(tokenizer).__name__,
        getattr(tokenizer, "revision", None) or getattr(tokenizer, "_commit_hash", None),
        getattr(tokenizer, "chat_template", ""),
        getattr(tokenizer, "vocab_size", None),
        len(tokenizer),
        repr(sorted(getattr(tokenizer, "special_tokens_map", {}).items())),
    ):
        h.update(str(part).encode())
    return h.hexdigest()


def _render_cache_key(path, tokenizer, fmt, max_len, overflow, seed, objective) -> str:
    st = Path(path).stat()
    h = hashlib.sha256()
    parts = (
        RENDER_CACHE_VERSION,
        str(Path(path).resolve()),
        st.st_size,
        _file_sha256(Path(path)),  # content, not mtime: a same-size/same-mtime edit still invalidates
        _tokenizer_fingerprint(tokenizer),
        repr(fmt),
        max_len,
        overflow,
        seed,
        objective,
    )
    for part in parts:
        h.update(str(part).encode())
    return h.hexdigest()


def render_cached(path, tokenizer, fmt, max_len, overflow="drop", seed=42, objective="sft", force=False):
    """build_samples with a sidecar cache: a resume re-renders only when the sources or params changed.

    The cache is a pickle (``<data>.cache.pkl``), so loading it runs whatever it contains - fine for
    your own runs, worth knowing for a project directory you did not create.
    """
    cache = Path(str(path) + ".cache.pkl")
    meta = Path(str(path) + ".cache.json")
    key = _render_cache_key(path, tokenizer, fmt, max_len, overflow, seed, objective)
    if not force and cache.exists() and meta.exists():
        try:
            if json.loads(meta.read_text(encoding="utf-8")).get("key") == key:
                with cache.open("rb") as fh:
                    samples, counts = pickle.load(fh)
                return samples, counts, True
        except Exception:
            pass
    samples, counts = build_samples(path, tokenizer, fmt, max_len, overflow, seed, objective)
    if not samples:
        from brewery_ai.etf.io import drop_report

        counts["dropped_records"] = drop_report(path)  # why records were skipped (invalid rows, not preference pairs, ...)
    try:
        # write both sidecars via a temp file: a crash mid-dump must not leave a truncated pickle
        tmp_cache = cache.with_suffix(".pkl.tmp")
        with tmp_cache.open("wb") as fh:
            pickle.dump((samples, counts), fh)
        tmp_meta = meta.with_suffix(".json.tmp")
        tmp_meta.write_text(json.dumps({"key": key, "version": RENDER_CACHE_VERSION}), encoding="utf-8")
        os.replace(tmp_cache, cache)
        os.replace(tmp_meta, meta)  # meta last: it is the marker that makes the cache usable
    except Exception as exc:  # noqa: BLE001 - a cache miss must never fail the run
        log.debug("could not write the render cache for %s: %s", path, exc)
    return samples, counts, False
