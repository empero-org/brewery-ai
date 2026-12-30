"""Quick generation with a finished run, to taste the brew (worker side)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from brewery_ai.train.config import TrainJob


def _load_run_job(run_dir: str | Path) -> TrainJob:
    """The job.yaml of a run directory, with a plain message when the directory is not a run."""
    path = Path(run_dir) / "job.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{run_dir} is not a run directory (no job.yaml)")
    return TrainJob.load(path)


def _prompt_text(prompt: Any) -> str:
    """The prompt string for a result row's ``prompt`` field (plain text, a record dict, or a message list)."""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, dict):
        for key in ("prompt", "text", "content"):
            if isinstance(prompt.get(key), str):
                return prompt[key]
        if isinstance(prompt.get("messages"), list):
            prompt = prompt["messages"]
    if isinstance(prompt, list):
        for message in reversed(prompt):
            if isinstance(message, dict) and message.get("role") == "user" and isinstance(message.get("content"), str):
                return message["content"]
        if prompt and isinstance(prompt[-1], dict) and isinstance(prompt[-1].get("content"), str):
            return prompt[-1]["content"]
    return str(prompt)


def _messages(prompt: Any, system: str | None) -> list[dict[str, str]]:
    if isinstance(prompt, list):
        return prompt
    if isinstance(prompt, dict):
        if isinstance(prompt.get("messages"), list):
            return prompt["messages"]
        for key in ("prompt", "text", "content"):
            if isinstance(prompt.get(key), str):
                prompt = prompt[key]
                break
        else:
            print(f"warning: prompt record has no messages or text; using its repr: {prompt!r}", flush=True)
    messages = [{"role": "system", "content": system}] if system else []
    return [*messages, {"role": "user", "content": str(prompt)}]


def configure_generation_cache(model: Any, info: Any) -> None:
    """Disable KV caching for profiles that need it (Quark's remote-code generation is cache-sensitive)."""
    loading = info.profile.loading
    if loading.get("disable_generation_cache") or loading.get("trust_remote_code"):
        model.config.use_cache = False
        if hasattr(model, "generation_config"):
            model.generation_config.use_cache = False


def load_run_tokenizer(run_dir: Path):
    """Load a finished run's job, model profile and tokenizer without loading the model."""
    from transformers import AutoTokenizer

    from brewery_ai.train import model as tmodel

    job = _load_run_job(run_dir)
    info = job.resolved_model()
    final = run_dir / "final"
    tok = AutoTokenizer.from_pretrained(final, token=tmodel.hf_token(), **tmodel.load_extra_kwargs(info))
    return job, info, tok


def load_finetuned(run_dir: Path):
    from peft import PeftModel

    from brewery_ai.train import model as tmodel
    from brewery_ai.train.runner import resolve_start

    job, info, tok = load_run_tokenizer(run_dir)
    final = run_dir / "final"
    precision = tmodel.resolve_precision("auto", info)
    if job.method == "full":
        model: Any = tmodel.load_model(info, "full", precision, source=str(final))
        is_adapter = False
    else:
        start = resolve_start(job, run_dir, info)  # earlier stage's merged weights, or None for the base model
        quant = job.lora.quant if job.lora else "nf4"
        base = tmodel.load_model(info, job.method, precision, source=start or info.id, quant=quant)
        model = PeftModel.from_pretrained(base, final)
        is_adapter = True
    model.eval()
    model.config.use_cache = True
    configure_generation_cache(model, info)
    return job, info, tok, model, is_adapter


def _generate_vllm(run_dir: Path, prompts: list[Any], *, system: str | None, compare_base: bool, max_new_tokens: int, thinking: bool) -> list[dict[str, Any]] | None:
    """Batched vLLM generation: one call for every prompt, LoRA attached, base comparison on request.

    Returns None when vLLM is not installed, so generate() falls back to transformers.
    """
    from transformers import AutoTokenizer

    from brewery_ai.train import model as tmodel
    from brewery_ai.train import vllm_backend

    if not vllm_backend.vllm_available():
        return None
    job = _load_run_job(run_dir)
    info = job.resolved_model()
    final = run_dir / "final"
    tok = AutoTokenizer.from_pretrained(final)
    is_adapter = job.method != "full"
    adapter = str(final) if is_adapter else None
    sampling = info.sampling("thinking" if thinking else "default")
    stop = tmodel.stop_token_ids(tok, info)
    fmt = info.chat_format_dict()
    texts: list[str] = []
    convs = []
    for prompt in prompts:
        kwargs: dict[str, Any] = {}
        if fmt.get("thinking_flag"):
            kwargs[fmt["thinking_flag"]] = thinking
        convs.append(_messages(prompt, system))
        texts.append(str(tok.apply_chat_template(convs[-1], add_generation_prompt=True, tokenize=False, **kwargs)))
    base_id = info.id
    if is_adapter:
        from brewery_ai.train.runner import resolve_start

        base_id = resolve_start(job, run_dir, info) or info.id
    llm = vllm_backend.make_llm(base_id, adapter_path=adapter, max_lora_rank=job.lora.rank if job.lora else 16, trust_remote_code=bool(getattr(getattr(info, "profile", None), "loading", {}).get("trust_remote_code")))
    answers = vllm_backend.generate_batch(base_id, texts, adapter_path=adapter, sampling=sampling, max_new_tokens=max_new_tokens, stop_token_ids=stop, llm=llm) or []
    base_answers = None
    if compare_base and is_adapter:
        base_answers = vllm_backend.generate_batch(base_id, texts, sampling=sampling, max_new_tokens=max_new_tokens, stop_token_ids=stop, llm=llm) or []
    rows = []
    for i, prompt in enumerate(prompts):
        row: dict[str, Any] = {"prompt": _prompt_text(prompt), "messages": convs[i], "finetuned": answers[i]}
        if base_answers is not None:
            row["base"] = base_answers[i]
        rows.append(row)
    return rows


def generate(
    run_dir: str | Path,
    prompts: list[Any],
    *,
    system: str | None = None,
    compare_base: bool = False,
    max_new_tokens: int = 256,
    thinking: bool = False,
    use_vllm: bool = False,
) -> list[dict[str, Any]]:
    import os

    import torch

    from brewery_ai.train import model as tmodel

    run_dir = Path(run_dir)
    if use_vllm or os.environ.get("BREWERY_VLLM") == "1":
        rows = _generate_vllm(run_dir, prompts, system=system, compare_base=compare_base, max_new_tokens=max_new_tokens, thinking=thinking)
        if rows is not None:
            return rows
    job, info, tok, model, is_adapter = load_finetuned(run_dir)
    sampling = info.sampling("thinking" if thinking else "default")
    stop = tmodel.stop_token_ids(tok, info)
    fmt = info.chat_format_dict()
    device = next(model.parameters()).device
    results = []
    for prompt in prompts:
        kwargs: dict[str, Any] = {}
        if fmt.get("thinking_flag"):
            kwargs[fmt["thinking_flag"]] = thinking
        messages = _messages(prompt, system)
        enc = tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", **kwargs
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        n = enc["input_ids"].shape[1]
        gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=True, eos_token_id=stop, pad_token_id=tok.pad_token_id, **sampling)

        def run_once(enc=enc, gen_kwargs=gen_kwargs, n=n) -> str:
            with torch.no_grad():
                out = model.generate(**enc, **gen_kwargs)
            return tok.decode(out[0][n:], skip_special_tokens=True).strip()

        row = {"prompt": _prompt_text(prompt), "messages": messages, "finetuned": run_once()}
        if compare_base and is_adapter:
            with model.disable_adapter():
                row["base"] = run_once()
        results.append(row)
    return results


DEFAULT_PROMPTS = ["Say hello in one short sentence."]


def _load_prompts(path: str | Path) -> list[Any]:
    """Read a prompts file: a JSON array or one JSON value per line (as `brewery test`/`candidates` write)."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError as exc:
            raise ValueError(f"prompts file {path} is not valid JSON or JSONL: {exc}") from exc
    return data if isinstance(data, list) else [data]


def _resolve_prompts(run_dir: str | Path, prompts_file: str | None) -> list[Any]:
    """Find the prompts file: explicit path, then prompts.json in the run folder or the cwd.

    Without a file, fall back to one built-in prompt so `brewery test .` just works.
    """
    if prompts_file:
        return _load_prompts(prompts_file)
    for candidate in (Path(run_dir) / "prompts.json", Path.cwd() / "prompts.json"):
        if candidate.exists():
            return _load_prompts(candidate)
    return list(DEFAULT_PROMPTS)


def main_test(run_dir: str, prompts_file: str | None, out: str, compare_base: bool, system: str | None, thinking: bool, max_new_tokens: int) -> int:
    prompts = _resolve_prompts(run_dir, prompts_file)
    job = _load_run_job(run_dir)
    if job.modality == "image":
        from brewery_ai.train.image import sample_images

        rows = sample_images(Path(run_dir), prompts, compare_base=compare_base, prefix="test")
    else:
        rows = generate(run_dir, prompts, system=system, compare_base=compare_base, thinking=thinking, max_new_tokens=max_new_tokens)
    Path(out).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False))
    return 0


def candidates(run_dir: str | Path, prompts: list[Any], *, n: int = 2, max_new_tokens: int = 512, thinking: bool = False) -> list[dict[str, Any]]:
    """Sample ``n`` different answers per prompt from a finished run (for preference collection)."""
    import torch

    from brewery_ai.train import model as tmodel

    run_dir = Path(run_dir)
    job, info, tok, model, _ = load_finetuned(run_dir)
    sampling = dict(info.sampling("thinking" if thinking else "default"))
    sampling["temperature"] = max(float(sampling.get("temperature", 0.7)), 0.8)  # a little extra variety between candidates
    stop = tmodel.stop_token_ids(tok, info)
    fmt = info.chat_format_dict()
    device = next(model.parameters()).device
    rows = []
    for prompt in prompts:
        messages = _messages(prompt, None)
        while messages and messages[-1].get("role") == "assistant":
            messages = messages[:-1]
        kwargs: dict[str, Any] = {}
        if fmt.get("thinking_flag"):
            kwargs[fmt["thinking_flag"]] = thinking
        enc = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", **kwargs)
        enc = {k: v.to(device) for k, v in enc.items()}
        length = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, num_return_sequences=n, eos_token_id=stop, pad_token_id=tok.pad_token_id, **sampling)
        texts = [tok.decode(seq[length:], skip_special_tokens=True).strip() for seq in out]
        rows.append({"messages": messages, "candidates": texts})
    return rows


def main_candidates(run_dir: str, prompts_file: str, out: str, n: int, max_new_tokens: int, thinking: bool) -> int:
    prompts = _load_prompts(prompts_file)
    rows = candidates(run_dir, prompts, n=n, max_new_tokens=max_new_tokens, thinking=thinking)
    with open(out, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"prompts": len(rows), "candidates_per_prompt": n, "out": out}))
    return 0
