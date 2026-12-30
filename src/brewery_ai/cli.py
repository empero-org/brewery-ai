"""``brewery`` command line.

Interactive use:  ``brewery`` (start or resume a project), ``brewery new NAME``, ``brewery setup``.
Utilities:        ``brewery doctor``, ``brewery hardware``, ``brewery models``, ``brewery etf ...``.
Worker commands:  ``brewery train|chain|test|candidates|export|push`` — run on the training machine.

Worker commands import only the light training modules (no UI, no LLM SDKs).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from brewery_ai import __version__


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="brewery", description="Brewery by Empero — brew your own AI model.")
    p.add_argument("--version", action="version", version=f"brewery-ai {__version__}")
    p.add_argument("--project", help="project folder (default: the current folder or its parents)")
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("chat", help="start or resume the guided session (default)")
    n = sub.add_parser("new", help="create a new project and start")
    n.add_argument("name", nargs="?")
    sub.add_parser("setup", help="choose or change the AI that guides you")
    d = sub.add_parser("doctor", help="check the installation, the guiding AI and this computer")
    d.add_argument("--fix", action="store_true", help="apply safe automatic fixes (config dir, llama.cpp checkout/build)")
    h = sub.add_parser("hardware", help="show this computer's (or a server's) hardware")
    h.add_argument("--ssh", help="SSH command of a server to inspect instead")
    m = sub.add_parser("models", help="list supported base models")
    m.add_argument("--modality", choices=["text", "image", "embedding"])
    m.add_argument("--all", action="store_true", help="include raw pretrained checkpoints")
    pr = sub.add_parser("profiles", help="model profiles: list, search, add, validate, template, export")
    pr_sub = pr.add_subparsers(dest="profiles_cmd")
    pr_sub.add_parser("list", help="list shipped + community model profiles")
    ps = pr_sub.add_parser("search", help="search profiles by name / family / modality / category")
    ps.add_argument("query", nargs="?")
    ps.add_argument("--modality", choices=["text", "image", "embedding"])
    ps.add_argument("--family")
    ps.add_argument("--category")
    pa = pr_sub.add_parser("add", help="install a community profile YAML (validated against the schema)")
    pa.add_argument("source")
    pa.add_argument("--name", help="install as this family / filename")
    pr_sub.add_parser("validate", help="lint every profile against the schema")
    pr_sub.add_parser("template", help="print a minimal community-profile skeleton")
    pe = pr_sub.add_parser("export", help="write the machine-readable all-profiles catalog")
    pe.add_argument("--out", help="write the catalog to this file instead of stdout")
    rp = sub.add_parser("recipe", help="shareable training recipes: export, import, list, show, try")
    rp_sub = rp.add_subparsers(dest="recipe_cmd")
    rpe = rp_sub.add_parser("export", help="export a draft or finished job as a shareable recipe")
    rpe.add_argument("job_id")
    rpe.add_argument("name")
    rpe.add_argument("--suite", help="attach a stored eval suite by name")
    rpe.add_argument("--notes")
    rpi = rp_sub.add_parser("import", help="install a recipe file into this project")
    rpi.add_argument("source")
    rp_sub.add_parser("list", help="list this project's recipes")
    rps = rp_sub.add_parser("show", help="print a recipe")
    rps.add_argument("name")
    rpt = rp_sub.add_parser("try", help="print the propose_training_config proposal for a recipe on your own data")
    rpt.add_argument("name")
    rpt.add_argument("--training-set", required=True)

    s = sub.add_parser("status", help="training jobs of this project")
    s.add_argument("job", nargs="?")
    sp = sub.add_parser("stop", help="ask a running training job to save a checkpoint and stop")
    sp.add_argument("job", nargs="?")
    rt = sub.add_parser("retry", help="resume a crashed (preempted) job from its latest checkpoint")
    rt.add_argument("job", nargs="?")
    rt.add_argument("--max-retries", type=int, default=3, help="retry cap per job (default 3)")
    rn = sub.add_parser("rent", help="rent a cloud GPU on RunPod under a spending cap")
    rn.add_argument("gpu", nargs="?", help="catalog GPU key (rtx4090, a100_80, h100, ...)")
    rn.add_argument("--hours", type=float, help="how long the job needs, for the estimate")
    rn.add_argument("--budget", type=float, help="hard spending cap in USD")
    rn.add_argument("--max-hourly", type=float, default=None, help="refuse a pod priced above this $/h (default: budget / hours)")
    rn.add_argument("--spot", action="store_true", help="ask for an interruptible (spot) pod")
    rn.add_argument("--yes", action="store_true", help="confirm the spend without asking")
    rn.add_argument("--list", action="store_true", help="list the rentals recorded in this project")
    rn.add_argument("--watch", action="store_true", help="stay running and tear down rentals when their budget cap is reached")
    rn.add_argument("--interval", type=float, default=30.0, help="seconds between budget checks with --watch (default 30)")

    rn.add_argument("--terminate", metavar="INSTANCE_ID", help="terminate a rented instance")
    nb = sub.add_parser("notebook", help="run a staged training run on a free notebook GPU (Kaggle)")
    nb.add_argument("run_dir", help="staged run folder (job.yaml + data/)")
    nb.add_argument("--owner", required=True, help="Kaggle username that owns the kernel")
    nb.add_argument("--slug", default=None, help="kernel slug (default: the run folder name)")
    nb.add_argument("--gpu", default="T4", help="GPU session: T4 (default) or none")
    nb.add_argument("--timeout", type=float, default=3600.0, help="give up after this many seconds (default 3600)")
    nb.add_argument("--poll-interval", type=float, default=10.0, help="seconds between status polls")
    nb.add_argument("--fetch", default=None, metavar="DIR", help="download the kernel output here when it succeeds")
    nb.add_argument("--platform", choices=["kaggle", "colab"], default="kaggle")
    w = sub.add_parser("watch", help="live dashboard of a run: progress, loss curve, throughput, ETA")
    w.add_argument("run_dir")
    w.add_argument("--follow", action="store_true", help="keep polling until the run ends")
    w.add_argument("--interval", type=float, default=2.0, help="seconds between refreshes (default 2)")

    w.add_argument("--notify", action="store_true", help="desktop notification when a followed run ends")



    est = sub.add_parser("estimate", help="memory, time and rental cost estimate for a job file")
    est.add_argument("job")
    est.add_argument("--gpu", default=None, help="catalog GPU key or name (default: this machine GPU)")
    est.add_argument("--provider", default=None, help="rental provider for the price (default: cheapest)")
    est.add_argument("--calibration", default=None, help="calibration log to learn from (default: the user calibration.jsonl)")
    est.add_argument("--no-calibration", action="store_true", help="ignore calibration data and show the raw estimate")
    cal = sub.add_parser("calibrate", help="show estimator calibration from finished runs (predicted vs measured)")
    cal.add_argument("--json", action="store_true", help="print the raw JSON")
    cal.add_argument("--path", default=None, help="calibration log (default: the user calibration.jsonl)")
    cmp = sub.add_parser("compare", help="side-by-side comparison of two runs")
    cmp.add_argument("run_a")
    cmp.add_argument("run_b")
    cmp.add_argument("--json", action="store_true")
    d = sub.add_parser("data", help="dataset tools: stats, split, scrub")
    d_sub = d.add_subparsers(dest="data_cmd")
    ds = d_sub.add_parser("stats", help="length percentiles and token budget of a JSONL dataset")
    ds.add_argument("path")
    ds.add_argument("--json", action="store_true")
    ds = d_sub.add_parser("split", help="write a deterministic train/val split of a JSONL dataset")
    ds.add_argument("path")
    ds.add_argument("--val-frac", type=float, default=0.05)
    ds.add_argument("--seed", type=int, default=42)
    ds.add_argument("--out-dir", default=None)
    ds = d_sub.add_parser("scrub", help="redact e-mails, phones, IPs and card-like numbers in a JSONL dataset")
    ds.add_argument("path")
    ds.add_argument("--out", default=None)
    b = sub.add_parser("bench", help="quick hardware benchmark: bf16 matmul TFLOPS and memory bandwidth")
    b.add_argument("--size", type=int, default=None, help="matmul size (default 4096 on GPU, 1024 on CPU)")
    b.add_argument("--json", action="store_true", help="print the raw JSON")

    etf = sub.add_parser("etf", help="work with ETF (Empero Trace Format) files")
    etf_sub = etf.add_subparsers(dest="etf_cmd")
    v = etf_sub.add_parser("validate", help="check an ETF .jsonl file")
    v.add_argument("file")
    st = etf_sub.add_parser("stats", help="statistics of an ETF file")
    st.add_argument("file")
    c = etf_sub.add_parser("convert", help="convert a dataset (HF id or local file) to ETF")
    c.add_argument("source", help="Hugging Face dataset id or a local file/folder")
    c.add_argument("--out", required=True)
    c.add_argument("--config")
    c.add_argument("--split", default="train")
    c.add_argument("--mapping", help="JSON mapping (see docs/etf.md); default: auto-detect")
    c.add_argument("--max-rows", type=int, default=None)
    ed = etf_sub.add_parser("dedupe", help="drop duplicate records (exact, or near-duplicates by normalized text)")
    ed.add_argument("file")
    ed.add_argument("--out", help="write the deduplicated .jsonl here (default: <name>.deduped.jsonl)")
    ed.add_argument("--near", action="store_true", help="also collapse near-duplicates (case/punctuation/whitespace insensitive)")
    ef = etf_sub.add_parser("filter", help="keep records passing length/substring/regex rules")
    ef.add_argument("file")
    ef.add_argument("--out", help="write the kept records here (default: <name>.filtered.jsonl)")
    ef.add_argument("--min-chars", type=int, default=1, help="drop records with less text (default 1: keeps non-empty)")
    ef.add_argument("--max-chars", type=int, help="drop records with more text")
    ef.add_argument("--contains", help="keep only records whose text contains this (case-insensitive)")
    ef.add_argument("--exclude", help="drop records whose text contains this (case-insensitive)")
    ef.add_argument("--regex", help="keep only records matching this regex")
    eq = etf_sub.add_parser("quality", help="flag quality problems (duplicates, short/empty, repetition)")
    eq.add_argument("file")
    es = etf_sub.add_parser("select", help="score and select the most useful records (active data selection)")
    es.add_argument("file")
    es.add_argument("--out", help="write selected records here (default: <name>.selected.jsonl)")
    es.add_argument("--keep-fraction", type=float, default=0.5, help="fraction of records to keep (default 0.5)")
    es.add_argument("--top-k", type=int, help="keep at most this many records")
    es.add_argument("--min-score", type=float, help="drop records below this adjusted score")
    es.add_argument("--near", action="store_true", help="also collapse near-duplicates before selection")
    es.add_argument("--min-chars", type=int, default=1, help="drop records with less text before selection")
    es.add_argument("--max-chars", type=int, help="drop records with more text before selection")
    es.add_argument("--diversity-weight", type=float, default=0.2, help="penalty for overlap with already-selected records")
    es.add_argument("--seed", type=int, default=42)
    es.add_argument("--losses", help="JSON list/object of student losses by record index (higher = harder/more useful)")
    es.add_argument("--manifest", help="write the selection manifest here (default: <out>.manifest.json)")
    etf_sub.add_parser("schema", help="print the ETF JSON Schema")

    vf = sub.add_parser("verifier", help="audit GRPO reward verifiers")
    vf_sub = vf.add_subparsers(dest="verifier_cmd")
    va = vf_sub.add_parser("audit", help="score labelled/unlabelled cases and report verifier failure modes")
    va.add_argument("--job", help="job YAML containing a verifier block")
    va.add_argument("--spec", help="JSON file containing a verifier spec")
    va.add_argument("--cases", required=True, help="JSONL cases with prompt/completion and optional label/domain")
    va.add_argument("--out", help="write the audit JSON here")

    # worker commands
    t = sub.add_parser("train", help="[worker] run a training job")
    t.add_argument("job")
    t.add_argument("--resume", action="store_true")
    t.add_argument("--compile", action="store_true", help="torch.compile the model: slower to start, faster steps")
    t.add_argument("--compile-mode", choices=["default", "lite", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune"], help="torch.compile mode")
    t.add_argument("--attn", help="attention backend: sdpa (default), eager, auto (best installed), flex_attention, flash_attention_2/3/4 (need flash-attn; 3 needs Hopper, 4 needs Blackwell)")
    t.add_argument("--workers", type=int, help="dataloader workers (0 = load in the main process)")

    t.add_argument("--liger", action="store_true", help="use liger-kernel fused kernels (linear CE, RMSNorm, RoPE, SwiGLU); needs liger-kernel")


    t.add_argument("--auto-batch", action="store_true", help="probe the largest per-device batch size that fits before training")
    t.add_argument("--mlx", action="store_true", help="run on the experimental MLX backend (Apple Silicon; needs mlx-lm)")
    t.add_argument("--best-checkpoint", action="store_true", help="keep the checkpoint with the best eval loss and load it at the end (needs eval data)")
    t.add_argument("--early-stop", type=int, default=None, help="stop after N evaluations without eval-loss improvement (0 = off)")
    ch = sub.add_parser("chain", help="[worker] run several stages back-to-back")
    ch.add_argument("jobs", nargs="+")
    ch.add_argument("--resume", action="store_true", help="resume each stage from its latest complete checkpoint")

    tk = sub.add_parser("talk", help="[worker] chat with a tuned run (or its base model) in a multi-turn loop")
    tk.add_argument("run_dir")
    tk.add_argument("--system", default=None, help="system prompt for the conversation")
    tk.add_argument("--max-new-tokens", type=int, default=256)
    ts = sub.add_parser("test", help="[worker] generate with a finished run")
    ts.add_argument("run_dir")
    ts.add_argument("--prompts", default=None, help="prompts JSON file (default: prompts.json in the run folder or cwd, else one built-in prompt)")
    ts.add_argument("--out", required=True, help="JSONL file to write (one row per prompt)")
    ts.add_argument("--compare-base", action="store_true")
    ts.add_argument("--system")
    ts.add_argument("--thinking", action="store_true")
    ts.add_argument("--max-new-tokens", type=int, default=300)
    cd = sub.add_parser("candidates", help="[worker] sample several answers per prompt")
    cd.add_argument("run_dir")
    cd.add_argument("--prompts", required=True)
    cd.add_argument("--out", required=True, help="JSONL file to write (one row per prompt)")
    cd.add_argument("--n", type=int, default=2)
    cd.add_argument("--max-new-tokens", type=int, default=512)
    cd.add_argument("--thinking", action="store_true")
    ev = sub.add_parser("eval", help="eval suites: run [worker], list, show, add")
    ev_sub = ev.add_subparsers(dest="eval_cmd")
    evr = ev_sub.add_parser("run", help="[worker] evaluate a finished run against an eval suite")
    evr.add_argument("run_dir")
    evr.add_argument("--suite", required=True, help="eval suite file (YAML or JSON) inside the run folder")
    evr.add_argument("--out", default="eval.jsonl")
    evr.add_argument("--summary", default="eval_summary.json")
    evr.add_argument("--baseline", help="previous eval_summary.json for the regression gate")
    evr.add_argument("--threshold", type=float, default=0.8, help="minimum pass_rate to pass the gate")
    evr.add_argument("--tolerance", type=float, default=0.0, help="allowed pass_rate drop below the baseline")
    evr.add_argument("--thinking", action="store_true")
    evr.add_argument("--max-items", type=int, default=None, help="evaluate only the first N suite items (default: all)")
    evr.add_argument("--max-new-tokens", type=int, default=None, help="override the per-item token budget (default: each item own or 256)")

    evp = ev_sub.add_parser("report", help="[worker] render a markdown report from eval_summary.json")
    evp.add_argument("run_dir")
    evp.add_argument("--summary", default="eval_summary.json")
    evp.add_argument("--rows", default="eval.jsonl")
    evp.add_argument("--out", default="eval_report.md")
    ev_sub.add_parser("list", help="list this project's eval suites")
    evs = ev_sub.add_parser("show", help="print one of this project's eval suites")
    evs.add_argument("name")
    eva = ev_sub.add_parser("add", help="register an eval suite file into this project")
    eva.add_argument("name")
    eva.add_argument("--from", dest="source", required=True, help="YAML/JSON suite file to copy in")
    ex = sub.add_parser("export", help="[worker] package a finished run, or convert it to GGUF")
    ex.add_argument("run_dir")
    ex.add_argument("--out", help="folder to package the run into (instead of --gguf)")
    ex.add_argument("--merge", action="store_true", help="text: merge the adapter into the base weights; image (SDXL): fuse the LoRA into a standalone pipeline")
    ex.add_argument("--readme", help="path to a README.md to include in the export")
    ex.add_argument("--checkpoint", type=int, help="image LoRAs: export checkpoints/checkpoint-N instead of final")
    ex.add_argument("--gguf", help="convert a finished TEXT run to GGUF at this path (needs a llama.cpp checkout)")
    ex.add_argument("--quant", default="Q4_K_M", help="GGUF quantization: F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M, Q2_K")
    ex.add_argument("--llama-cpp-dir", help="llama.cpp checkout with convert_hf_to_gguf.py + a built llama-quantize (or set $LLAMA_CPP / PATH)")
    ex.add_argument("--no-smoke-test", action="store_true", help="GGUF: skip reading the converted file back")
    pu = sub.add_parser("push", help="[worker] upload a folder to the Hugging Face Hub")
    pu.add_argument("folder")
    pu.add_argument("--repo", required=True)
    pu.add_argument("--card-repo", help="repo id the model card was written for (rewritten to --repo)")
    pu.add_argument("--run-dir", help="run folder whose job/profile should receive the publication back-reference")
    vis = pu.add_mutually_exclusive_group()
    vis.add_argument("--private", action="store_true", default=True)
    vis.add_argument("--public", action="store_true")
    pu.add_argument("--yes", action="store_true", help="confirm a public upload (--public puts the model on the internet)")
    ck = sub.add_parser("checkpoint", help="checkpoint version ledger: list, promote")
    ck_sub = ck.add_subparsers(dest="checkpoint_cmd")
    ckl = ck_sub.add_parser("list", help="list recorded checkpoint versions for a run")
    ckl.add_argument("run_dir")
    ckp = ck_sub.add_parser("promote", help="mark a checkpoint version released/current")
    ckp.add_argument("run_dir")
    ckp.add_argument("version")
    return p


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("PROMPT_TOOLKIT_NO_CPR", "1")  # embedded terminals often lack cursor-position reports
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to legacy code pages; schema/UI text carries non-ASCII (arrows, glyphs)
        try:
            reconfigure = getattr(stream, "reconfigure", None)
            if stream is not None and stream.encoding and stream.encoding.lower().replace("-", "") != "utf8" and reconfigure:
                reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):  # captured/redirected streams without reconfigure (pytest, pipes)
            pass
    for key, value in list(os.environ.items()):  # settings from the Homebrew days keep working
        if key.startswith("HOMEBREW_AI_"):
            os.environ.setdefault("BREWERY_AI_" + key[len("HOMEBREW_AI_"):], value)
    args = _parser().parse_args(argv)
    cmd = args.cmd or "chat"
    if cmd in ("chat", "new"):  # download bars would scribble over the chat; Brewery shows its own progress
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
    try:
        if cmd == "train":
            from brewery_ai.train.runner import run

            return run(args.job, resume=args.resume, overrides={
                "compile": True if args.compile else None,
                "compile_mode": args.compile_mode,
                "attn_implementation": args.attn,
                "num_workers": args.workers,
                "liger": True if args.liger else None,
                "auto_batch_size": True if args.auto_batch else None,
                "best_checkpoint": True if args.best_checkpoint else None,
                "early_stop_patience": args.early_stop,
                "backend": "mlx" if args.mlx else None,
            })
        if cmd == "chain":
            from brewery_ai.train.runner import run_chain

            return run_chain(args.jobs, resume=args.resume)
        if cmd == "talk":
            from brewery_ai.train.chat import make_session, run_cli

            session = make_session(args.run_dir, system=args.system, max_new_tokens=args.max_new_tokens)
            return run_cli(session)
        if cmd == "test":
            from brewery_ai.train.infer import main_test

            return main_test(args.run_dir, args.prompts, args.out, args.compare_base, args.system, args.thinking, args.max_new_tokens)
        if cmd == "candidates":
            from brewery_ai.train.infer import main_candidates

            return main_candidates(args.run_dir, args.prompts, args.out, args.n, args.max_new_tokens, args.thinking)
        if cmd == "eval":
            return _eval(args)
        if cmd == "export":
            from brewery_ai.train.export import export_gguf, export_run

            if args.gguf:
                try:
                    report = export_gguf(args.run_dir, args.gguf, quant=args.quant, llama_cpp_dir=args.llama_cpp_dir, smoke_test=not args.no_smoke_test)
                except (FileNotFoundError, ValueError, RuntimeError) as exc:
                    print(str(exc))
                    return 1
                print(json.dumps(report))
                return 0
            if not args.out:
                print("export: give --out (package a folder) or --gguf (convert a text run to GGUF)")
                return 2
            try:
                report = export_run(args.run_dir, args.out, merge=args.merge, readme=args.readme, checkpoint=args.checkpoint)
            except (FileNotFoundError, ValueError) as exc:
                print(str(exc))
                return 1
            print(json.dumps(report))
            return 0
        if cmd == "push":
            from brewery_ai.data.hub import hf_token
            from brewery_ai.train.export import push_folder

            if not hf_token():
                print("No Hugging Face token found: run `hf auth login`, set the HF_TOKEN environment variable, or log in from the guided chat.")
                return 1
            if args.public and not args.yes:
                # `--public` puts the model on the internet; that needs a deliberate yes.
                print(f"--public makes {args.repo} readable by everyone. Pass --yes to confirm, or use --private.")
                return 2
            try:
                info = push_folder(args.folder, args.repo, private=not args.public, card_repo=args.card_repo, return_info=True)
            except Exception as exc:  # noqa: BLE001 - a failed upload must read as a message, not a traceback
                print(f"error: {exc}")
                return 1
            url = info["url"] if isinstance(info, dict) else info
            revision = info.get("revision") if isinstance(info, dict) else None
            try:
                from brewery_ai.models.registry import record_publication
                from brewery_ai.paths import find_project_root

                run_dir = Path(args.run_dir).expanduser() if getattr(args, "run_dir", None) else None
                project_root = Path(args.project).expanduser() if args.project else find_project_root(Path(args.folder))
                if project_root is None and run_dir is not None:
                    project_root = find_project_root(run_dir)
                if project_root is not None:
                    variant_id = args.repo
                    if run_dir is not None and (run_dir / "job.yaml").is_file():
                        from brewery_ai.train.config import TrainJob

                        variant_id = TrainJob.load(run_dir / "job.yaml").resolved_model().id
                    record_publication(project_root, run_dir, variant_id, args.repo, url, revision=revision)
            except Exception as exc:  # noqa: BLE001 - a failed record must not undo a successful upload
                print(f"warning: could not record the published-in back-reference: {exc}", flush=True)
            print(json.dumps({"url": url}))
            return 0
        if cmd == "checkpoint":
            return _checkpoint(args)
        if cmd == "etf":
            return _etf(args)
        if cmd == "verifier":
            return _verifier(args)
        if cmd == "models":
            return _models(args)
        if cmd == "profiles":
            return _profiles(args)
        if cmd == "recipe":
            return _recipe(args)
        if cmd == "hardware":
            return _hardware(args)
        if cmd == "doctor":
            return _doctor(args)
        if cmd == "estimate":
            return _estimate(args)
        if cmd == "calibrate":
            return _calibrate(args)
        if cmd == "compare":
            return _compare(args)
        if cmd == "data":
            return _data(args)
        if cmd == "bench":
            return _bench(args)
        if cmd == "watch":
            from brewery_ai.ui.watch import watch

            return watch(args.run_dir, follow=args.follow, interval=args.interval, notify=args.notify)
        if cmd == "status":
            return _status(args)
        if cmd == "stop":
            return _stop(args)
        if cmd == "retry":
            return _retry(args)
        if cmd == "rent":
            return _rent(args)
        if cmd == "notebook":
            return _notebook(args)
        if cmd == "setup":
            from brewery_ai.settings import load_settings
            from brewery_ai.ui.console import ConsoleUI
            from brewery_ai.ui.setup import setup_backend

            setup_backend(ConsoleUI(), load_settings())
            return 0
        return _chat(args, new_name=getattr(args, "name", None), force_new=cmd == "new")
    except KeyboardInterrupt:
        print()
        return 130
    except ValidationError as exc:
        print(f"invalid job file: {exc}")
        return 1
    except EOFError:
        print()
        print("no input (stdin closed)")
        return 1
    except (FileNotFoundError, UnicodeDecodeError, ValueError) as exc:
        print(f"error: {exc}")
        return 1


def _chat(args, new_name: str | None, force_new: bool) -> int:
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    from brewery_ai.agent.levels import resolve_level
    from brewery_ai.backends.base import BackendError
    from brewery_ai.backends.presets import make_backend
    from brewery_ai.paths import find_project_root
    from brewery_ai.project import Project
    from brewery_ai.settings import load_settings
    from brewery_ai.ui.console import ConsoleUI
    from brewery_ai.ui.repl import run_repl
    from brewery_ai.ui.setup import choose_level, create_project, setup_backend

    settings = load_settings()
    ui = ConsoleUI(color=settings.ui.color, emoji=settings.ui.emoji)
    if not settings.configured:
        ui.banner("first run")
        settings = setup_backend(ui, settings)
    root = Path(args.project).expanduser() if args.project else (None if force_new else find_project_root())
    if root is not None and (root / "brewery.yaml").exists():
        project = Project.load(root)
    else:
        if not force_new and not args.project:
            ui.console.print("[dim]No Brewery project here — let's start one.[/]")
        base = Path(args.project).expanduser() if args.project else Path.cwd()
        project = create_project(ui, base if args.project is None else base.parent, new_name or (base.name if args.project else None))
    if not project.state.level:
        project.state.level = resolve_level(settings.default_level) or choose_level(ui)
        project.save()
    assert settings.backend is not None
    try:
        backend = make_backend(settings.backend)
    except BackendError as exc:
        ui.error(str(exc))
        return 1
    run_repl(project, settings, backend, ui)
    return 0


def _etf(args) -> int:
    from brewery_ai.etf.io import validate_file

    if args.etf_cmd == "validate":
        report = validate_file(args.file)
        print(json.dumps(report.to_dict(), indent=1))
        return 0 if report.invalid == 0 else 1
    if args.etf_cmd == "stats":
        from brewery_ai.etf.stats import file_stats

        print(json.dumps(file_stats(args.file), indent=1))
        return 0
    if args.etf_cmd == "convert":
        from brewery_ai.data.prepare import import_dataset

        out = Path(args.out)
        src = {"type": "local", "path": args.source} if Path(args.source).expanduser().exists() else {"type": "hf", "id": args.source, "config": args.config, "split": args.split}
        name = out.name.removesuffix(".jsonl")
        import_report = import_dataset(out.parent if str(out.parent) else Path("."), name, src, mapping=json.loads(args.mapping) if args.mapping else None, max_rows=args.max_rows)
        print(json.dumps({k: v for k, v in import_report.items() if k != "samples"}, indent=1, default=str))
        return 0
    if args.etf_cmd in ("dedupe", "filter"):
        from brewery_ai.etf.curate import dedupe, filter_records
        from brewery_ai.etf.io import count_lines, read_records, write_records

        records = read_records(args.file)
        p = Path(args.file)
        stats: dict[str, Any]
        if args.etf_cmd == "dedupe":
            kept, stats = dedupe(records, near=args.near)
            dest = Path(args.out) if args.out else p.with_name(p.stem + ".deduped.jsonl")
        else:
            kept, dropped = filter_records(records, min_chars=args.min_chars, max_chars=args.max_chars, contains=args.contains, exclude=args.exclude, regex=args.regex)
            stats = {"dropped": dict(dropped)}
            dest = Path(args.out) if args.out else p.with_name(p.stem + ".filtered.jsonl")
        write_records(dest, kept)
        print(json.dumps({"path": str(p), "input": len(records), "invalid_skipped": max(0, count_lines(p) - len(records)), **stats, "kept": len(kept), "out": str(dest)}, indent=1))
        return 0
    if args.etf_cmd == "quality":
        from brewery_ai.etf.curate import quality_report
        from brewery_ai.etf.io import read_records

        print(json.dumps(quality_report(read_records(args.file)), indent=1))
        return 0
    if args.etf_cmd == "select":
        import hashlib
        from datetime import datetime, timezone

        from brewery_ai.etf.curate import curate_records
        from brewery_ai.etf.io import count_lines, read_records, write_records

        p = Path(args.file)
        records = read_records(p)
        loss_scorer = None
        if args.losses:
            raw_losses = json.loads(Path(args.losses).read_text(encoding="utf-8"))
            if isinstance(raw_losses, dict):
                loss_map = {str(k): float(v) for k, v in raw_losses.items()}

                def loss_scorer(_record, index):
                    return loss_map.get(str(index), 0.0)
            elif isinstance(raw_losses, list):
                loss_list = [float(v) for v in raw_losses]

                def loss_scorer(_record, index):
                    return loss_list[index] if index < len(loss_list) else 0.0
            else:
                print("etf select: --losses must be a JSON list or object")
                return 2
        kept, select_report = curate_records(
            records,
            near=args.near,
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            keep_fraction=args.keep_fraction,
            top_k=args.top_k,
            min_score=args.min_score,
            loss_scorer=loss_scorer,
            diversity_weight=args.diversity_weight,
            seed=args.seed,
        )
        dest = Path(args.out) if args.out else p.with_name(p.stem + ".selected.jsonl")
        write_records(dest, kept)
        manifest_path = Path(args.manifest) if args.manifest else dest.with_suffix(dest.suffix + ".manifest.json")
        manifest = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source": str(p),
            "out": str(dest),
            "dataset_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "invalid_skipped": max(0, count_lines(p) - len(records)),
            **select_report,
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"path": str(p), "input": len(records), "invalid_skipped": manifest["invalid_skipped"], **select_report, "out": str(dest), "manifest": str(manifest_path)}, indent=1))
        return 0
    if args.etf_cmd == "schema":
        from importlib import resources

        print(resources.files("brewery_ai.etf").joinpath("etf.schema.json").read_text(encoding="utf-8"))
        return 0
    print("usage: brewery etf {validate,stats,convert,dedupe,filter,quality,select,schema} ...")
    return 2


def _verifier(args) -> int:
    cmd = getattr(args, "verifier_cmd", None)
    if cmd != "audit":
        print("usage: brewery verifier audit --job JOB.yaml --cases CASES.jsonl")
        return 2
    from brewery_ai.verifiers import audit_verifier, verifier_from_spec

    spec = None
    if args.job:
        from brewery_ai.train.config import TrainJob

        spec = TrainJob.load(args.job).verifier
    elif args.spec:
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    if not spec:
        print("verifier audit: give --job with a verifier block or --spec JSON")
        return 2
    try:
        verifier = verifier_from_spec(spec)
    except ValueError as exc:
        print(f"verifier audit: {exc}")
        return 2
    if verifier is None:
        print("verifier audit: the verifier spec is empty")
        return 2
    cases = [json.loads(line) for line in Path(args.cases).read_text(encoding="utf-8").splitlines() if line.strip()]
    audit_report = audit_verifier(verifier, cases)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(audit_report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(audit_report, indent=1, sort_keys=True))
    return 0 if audit_report["ok"] else 1


def _checkpoint(args) -> int:
    from brewery_ai.train.checkpoint import get_checkpoint_history, get_current_version, load_ledger, promote_to_released

    cmd = getattr(args, "checkpoint_cmd", None)
    if cmd is None:
        print("usage: brewery checkpoint {list,promote} ...")
        return 2
    run_dir = Path(args.run_dir).expanduser()
    try:
        if cmd == "list":
            ledger = load_ledger(run_dir)
            print(json.dumps({"run_dir": str(run_dir), "current": get_current_version(run_dir), "versions": get_checkpoint_history(run_dir), "schema_version": (ledger or {}).get("schema_version", 1)}, indent=1))
            return 0
        if cmd == "promote":
            if not promote_to_released(run_dir, args.version):
                print(f"unknown checkpoint version: {args.version}")
                return 1
            print(json.dumps({"run_dir": str(run_dir), "current": args.version, "status": "released"}))
            return 0
    except ValueError as exc:
        print(str(exc))
        return 1
    return 2


def _models(args) -> int:
    from rich.console import Console
    from rich.table import Table

    from brewery_ai.models.registry import search, summarize

    rows = summarize(search(modality=args.modality, include_base=args.all))
    table = Table(title="Supported base models")
    for col in ("id", "params (B)", "license", "methods", "objectives", "notes"):
        table.add_column(col)
    for r in rows:
        notes = ", ".join(x for x in ("recommended" if r["recommended"] else "", "gated" if r["gated"] else "", r["kind"] if r["kind"] != "instruct" else "") if x)
        params = f"{r['params_b']}" + (f" ({r['active_params_b']} active)" if r.get("active_params_b") else "")
        table.add_row(r["id"], params, r["license"], ",".join(r["methods"]), ",".join(r["objectives"]), notes)
    Console().print(table)
    return 0


def _profiles(args) -> int:
    from brewery_ai import model_profiles as MP

    cmd = getattr(args, "profiles_cmd", None)
    if cmd is None:
        print("usage: brewery profiles {list,search,add,validate,template,export} ...")
        return 2
    if cmd == "list":
        print(json.dumps(MP.list_profiles(), indent=1))
    elif cmd == "search":
        print(json.dumps(MP.search_profiles(args.query, modality=args.modality, family=args.family, category=args.category), indent=1))
    elif cmd == "add":
        try:
            dest = MP.add_profile(args.source, name=args.name)
        except Exception as exc:
            print(f"could not add profile: {exc}")
            return 1
        print(json.dumps({"installed": str(dest)}))
    elif cmd == "validate":
        results = MP.lint_profiles()
        bad = [r for r in results if not r["ok"]]
        print(json.dumps({"checked": len(results), "valid": len(results) - len(bad), "errors": bad}, indent=1))
        return 1 if bad else 0
    elif cmd == "template":
        print(MP.template_yaml())
    elif cmd == "export":
        from brewery_ai.models.registry import all_profiles_export

        catalog = all_profiles_export()
        if args.out:
            out = Path(args.out).expanduser()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(catalog + "\n", encoding="utf-8")
            print(json.dumps({"exported": str(out), "profiles": len(json.loads(catalog)["profiles"])}))
        else:
            print(catalog)
    return 0


def _recipe(args) -> int:
    cmd = getattr(args, "recipe_cmd", None)
    if cmd is None:
        print("usage: brewery recipe {export,import,list,show,try} ...")
        return 2
    import yaml

    from brewery_ai import recipe as R
    from brewery_ai.paths import find_project_root
    from brewery_ai.project import Project

    root = Path(args.project).expanduser() if args.project else find_project_root()
    if root is None:
        print("not inside a Brewery project")
        return 1
    project = Project.load(root)
    if cmd == "list":
        print(json.dumps({"dir": str(R.recipes_dir(project)), "recipes": R.list_recipes(project)}, indent=1))
        return 0
    if cmd == "show":
        try:
            print(yaml.safe_dump(R.load_recipe(project, args.name).to_dict(), sort_keys=False, allow_unicode=True))
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc))
            return 1
        return 0
    if cmd == "export":
        try:
            r = R.export_recipe(project, args.job_id, args.name, suite_name=args.suite, notes=args.notes or "")
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc))
            return 1
        print(json.dumps({"exported": r.name, "path": str(R.recipes_dir(project) / f"{r.name}.yaml")}, indent=1))
        return 0
    if cmd == "import":
        src = Path(args.source).expanduser()
        if not src.is_file():
            print(f"no such file: {src}")
            return 1
        try:
            r = R.import_recipe(project, src)
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc))
            return 1
        print(json.dumps({"imported": r.name}, indent=1))
        return 0
    if cmd == "try":
        try:
            proposal = R.try_recipe(project, args.name, args.training_set)
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc))
            return 1
        print(json.dumps({"proposal": proposal, "next": "pass these to propose_training_config (training_set is your own data)"}, indent=1))
        return 0
    return 2


def _hardware(args) -> int:
    from brewery_ai.agent.tools.compute import summarize_hardware

    if args.ssh:
        from brewery_ai.remote.bootstrap import probe_remote
        from brewery_ai.remote.sshutil import parse_ssh_command
        from brewery_ai.remote.target import SSHTarget

        report = probe_remote(SSHTarget(parse_ssh_command(args.ssh)))
    else:
        from brewery_ai.hardware.probe import probe

        report = probe(with_torch=True)
    print(json.dumps(summarize_hardware(report), indent=1))
    return 0


def _eval(args) -> int:
    """``brewery eval {run,list,show,add}`` - run is the worker command, the rest manage project suites."""
    if args.eval_cmd == "run":  # worker command: runs inside the run folder, no project needed
        from brewery_ai.train.eval import main_eval

        return main_eval(args.run_dir, args.suite, args.out, args.summary, baseline=args.baseline, threshold=args.threshold, tolerance=args.tolerance, thinking=args.thinking, max_items=args.max_items, max_new_tokens=args.max_new_tokens)
    if args.eval_cmd == "report":
        from brewery_ai.train.eval import write_report

        try:
            path = write_report(args.run_dir, args.summary, args.rows, args.out)
        except FileNotFoundError as exc:
            print(f"no eval summary found: {exc}")
            return 1
        print(path)
        return 0
    if args.eval_cmd is None:
        print("usage: brewery eval {run,report,list,show,add} ...")
        return 2
    import yaml

    from brewery_ai import suites
    from brewery_ai.paths import find_project_root
    from brewery_ai.project import Project

    root = Path(args.project).expanduser() if args.project else find_project_root()
    if root is None:
        print("not inside a Brewery project")
        return 1
    project = Project.load(root)
    if args.eval_cmd == "list":
        print(json.dumps({"dir": str(suites.suites_dir(project)), "suites": suites.list_suites(project)}, indent=1))
        return 0
    if args.eval_cmd == "show":
        try:
            print(yaml.safe_dump(suites.load_named(project, args.name), sort_keys=False, allow_unicode=True))
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc))
            return 1
        return 0
    if args.eval_cmd == "add":
        src = Path(args.source).expanduser()
        if not src.is_file():
            print(f"no such file: {src}")
            return 1
        try:
            path = suites.save_suite(project, args.name, suites.load_file(src))
        except (ValueError, FileNotFoundError) as exc:
            print(str(exc))
            return 1
        print(json.dumps({"saved": args.name, "path": str(path)}))
        return 0
    print(f"unknown eval command {args.eval_cmd!r}")
    return 2


def _resolve_data_file(job, job_dir: Path):
    """The job's training file: next to the job (staged run dirs), then the project root, then cwd."""
    from brewery_ai.paths import resolve_data_file

    return resolve_data_file(job, job_dir)


def _format_span(lo: float, hi: float) -> str:
    """Time band for the estimate: minutes under an hour, hours above."""
    return f"{lo:.2f}-{hi:.2f} h" if hi >= 1 else f"{lo * 60:.1f}-{hi * 60:.1f} min"


def _estimate(args) -> int:
    from brewery_ai.hardware import cost as cost_mod
    from brewery_ai.hardware.estimate import estimate_hours, estimate_memory, estimate_sample_tokens, shape_for_job
    from brewery_ai.hardware.gpus import BY_KEY, identify
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import TrainJob

    job = TrainJob.load(args.job)
    info = get_model(job.base_model)
    seq = job.data.max_seq_len or 1024
    job_path = Path(args.job)
    job_dir = job_path if job_path.is_dir() else job_path.parent
    data_file = _resolve_data_file(job, job_dir)
    tokens_per_sample = float(seq)
    sample_tokens: int | None = None
    if data_file is not None:
        stats = estimate_sample_tokens(data_file, seq)
        if stats:
            tokens_per_sample, p95 = stats
            sample_tokens = int(p95) + 1
    shape = shape_for_job(job, job_dir)
    gpu = None
    if args.gpu:
        gpu = BY_KEY.get(args.gpu) or identify(args.gpu)
    if gpu is None:
        try:
            import torch

            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                gpu = identify(name)
                if gpu is None:  # uncatalogued GPU (GB10, ...): size it from its own memory
                    from brewery_ai.hardware.gpus import generic

                    gpu = generic(torch.cuda.get_device_properties(0).total_memory / 1024.0 ** 3, name=name)
        except Exception:
            gpu = None
    from brewery_ai.hardware import calibration as cal_mod

    samples = [] if getattr(args, "no_calibration", False) else cal_mod.load_samples(getattr(args, "calibration", None) or cal_mod.calibration_path())
    # Scope the calibration to the device being priced: a factor measured on one GPU must not
    # be applied to another (a Spark is ~10x slower per token than the estimator assumes).
    gpu_key = gpu.key if gpu is not None else None
    factors = cal_mod.calibration_factors(samples, model_id=job.base_model, objective=job.objective, method=job.method, gpu=gpu_key)
    mem_factor = float(factors["mem_factor"]) if factors.get("count") else 1.0
    time_factor = float(factors["time_factor"]) if factors.get("time_count") else 1.0
    mem = estimate_memory(info, shape)
    from brewery_ai.train.config import compile_hint_for_job

    print(f"job: {job.job_id} ({job.method}, {job.objective}) on {job.base_model}")
    hint = compile_hint_for_job(job)
    if hint:
        print(hint)
    mem_note = f" [calibrated x{mem_factor:.2f} from {factors['count']} run(s); raw {mem.total_gb:.1f} GB]" if factors.get("count") and mem_factor != 1.0 else ""
    if factors.get("count") and gpu_key and factors.get("gpu_samples") and gpu_key not in factors["gpu_samples"]:
        mem_note += f" (from {', '.join(factors['gpu_samples'])} - a different device than {gpu_key})"
    print(f"memory: {mem.total_gb * mem_factor:.1f} GB" + (f" of {gpu.vram_gb:.0f} GB on {gpu.name}" if gpu else "") + mem_note)
    for note in mem.notes:
        print(f"note: {note}")
    if data_file is not None:
        long_note = f", long rows up to about {sample_tokens}" if sample_tokens else ""
        print(f"tokens per sample: about {tokens_per_sample:.0f} of {seq} max{long_note}, from the data file")
    elif job.data.train:
        print(f"note: data file {job.data.train} not found next to the job or in the project root; assuming every sample fills {seq} tokens")
    samples_n = float((job.data.num_train or 0) * job.optim.epochs)
    if job.optim.max_steps:
        samples_n = min(samples_n, float(job.optim.max_steps * job.effective_batch))
    tokens = samples_n * tokens_per_sample
    if gpu is not None and tokens > 0:
        lo, hi = estimate_hours(info, shape, tokens, gpu, job.runtime.num_gpus)
        time_note = f" [calibrated x{time_factor:.2f} from {factors['time_count']} timed run(s)]" if factors.get("time_count") and time_factor != 1.0 else ""
        if gpu_key and samples and not factors.get("time_count"):
            # There is a calibration log, but nothing measured on this device: the estimate
            # is uncorrected and the user should know that.
            time_note = " [no calibration for this GPU - the estimate is uncorrected]"
        lo, hi = lo * time_factor, hi * time_factor
        span = _format_span(lo, hi)
        tok = f"{tokens / 1e6:.1f}M" if tokens >= 1e6 else f"{tokens / 1e3:.1f}k"
        print(f"time: {span} for {tok} tokens on {job.runtime.num_gpus}x {gpu.name}{time_note}")
        price = cost_mod.price_for(gpu.key, args.provider)
        if price is not None:
            lo_usd = cost_mod.cost_usd(gpu.key, lo, args.provider, num_gpus=job.runtime.num_gpus) or 0.0
            hi_usd = cost_mod.cost_usd(gpu.key, hi, args.provider, num_gpus=job.runtime.num_gpus) or 0.0
            usd = f"${lo_usd:.2f}-${hi_usd:.2f}" if hi_usd >= 0.01 else f"${lo_usd:.4f}-${hi_usd:.4f}"
            print(f"cost: {usd} at ${price:.2f}/h per GPU ({args.provider or 'cheapest provider'})")
        else:
            print("cost: no rental price in the catalog for this GPU")
    else:
        print("time/cost: needs data.num_train and a known GPU (pass --gpu NAME)")
    return 0


def _calibrate(args) -> int:
    from brewery_ai.hardware import calibration as cal_mod

    path = Path(args.path) if args.path else cal_mod.calibration_path()
    samples = cal_mod.load_samples(path)
    report = cal_mod.calibration_report(samples)
    factors = cal_mod.calibration_factors(samples)
    if args.json:
        print(json.dumps({"path": str(path), "report": report, "factors": factors}, indent=1))
        return 0
    print(f"calibration: {path}")
    try:
        from brewery_ai.hardware.benchmark import read_benchmarks

        benches = read_benchmarks()
        if benches:
            b = benches[-1]
            frac = f" ({b['peak_fraction'] * 100:.0f} percent of catalog {b['catalog_tflops']})" if b.get("peak_fraction") else ""
            print(f"benchmark: {b.get('device')} - {b.get('matmul_tflops')} TFLOPS matmul{frac}, {b.get('memory_gb_s')} GB/s copy")
    except Exception:
        pass
    if not samples:
        print("no calibration samples yet: finish a GPU run and Brewery records predicted vs measured automatically")
        return 0
    if not report.get("count"):
        print(f"no calibration samples on the current basis yet ({report.get('legacy', 0)} older sample(s) ignored: they were predicted on the padded max_seq_len basis)")
        return 0
    legacy_note = f", {report['legacy']} older sample(s) ignored" if report.get("legacy") else ""
    print(f"samples: {report['count']} ({report['over_predicted']} over-predicted, {report['under_predicted']} under-predicted){legacy_note}")
    print(f"memory error: MAPE {report['mem_mape_pct']:.1f}%, MAE {report['mem_mae_gb']:.2f} GB, max {report['mem_max_err_gb']:.2f} GB")
    if report.get("time_count"):
        print(f"time error: MAE {report['time_mae_hours']:.3f} h over {report['time_count']} timed run(s)")
    print(f"global factor: memory x{factors['mem_factor']:.2f}, time x{factors['time_factor']:.2f} (median measured/predicted)")
    by_model: dict[str, list] = {}
    for s in samples:
        if s.basis != cal_mod.CURRENT_BASIS:
            continue  # the factors use the current basis only, so the per-model counts do too
        by_model.setdefault(s.model_id, []).append(s)
    print("by model:")
    for model_id in sorted(by_model):
        sub = by_model[model_id]
        f = cal_mod.calibration_factors(sub, model_id=model_id)
        print(f"  {model_id}: {len(sub)} run(s), memory x{f['mem_factor']:.2f}, time x{f['time_factor']:.2f}")
    by_gpu = report.get("by_gpu") or {}
    if len(by_gpu) > 1:
        # A factor is a property of the device; say which device each measurement came from.
        print("by device:")
        for device in sorted(by_gpu):
            sub = [s for s in samples if s.basis == cal_mod.CURRENT_BASIS and s.gpu == device]
            f = cal_mod.calibration_factors(sub, gpu=device)
            print(f"  {device}: {len(sub)} run(s), memory x{f['mem_factor']:.2f}, time x{f['time_factor']:.2f}")
    return 0


def _compare(args) -> int:
    from brewery_ai.train.compare import collect_run, compare_table

    a = collect_run(args.run_a)
    b = collect_run(args.run_b)
    if args.json:
        print(json.dumps({"a": a, "b": b}, ensure_ascii=False, indent=1))
        return 0
    print(compare_table(a, b))
    return 0


def _data(args) -> int:
    from brewery_ai.data import toolbox

    if args.data_cmd == "stats":
        info = toolbox.length_stats(toolbox.read_rows(args.path))
        if args.json:
            print(json.dumps(info, ensure_ascii=False))
            return 0
        print(f"{args.path}: {info['rows']} rows, {info['total_tokens']} tokens (estimated, mean {info['mean_tokens']}/row)")
        for label in ("chars", "tokens"):
            d = info[label]
            print(f"  {label}: p50 {d['p50']:.0f}  p90 {d['p90']:.0f}  p99 {d['p99']:.0f}  max {d['max']:.0f}")
        return 0
    if args.data_cmd == "split":
        rows = toolbox.read_rows(args.path)
        train, val = toolbox.split_rows(rows, val_frac=args.val_frac, seed=args.seed)
        src = Path(args.path)
        out_dir = Path(args.out_dir) if args.out_dir else src.parent
        train_path = toolbox.write_rows(train, out_dir / f"{src.stem}.train.jsonl")
        val_path = toolbox.write_rows(val, out_dir / f"{src.stem}.val.jsonl")
        print(f"train: {len(train)} rows -> {train_path}")
        print(f"val:   {len(val)} rows -> {val_path}")
        return 0
    if args.data_cmd == "scrub":
        src = Path(args.path)
        out = Path(args.out) if args.out else src.with_name(src.stem + ".scrubbed.jsonl")
        counts, n_rows = toolbox.scrub_file(src, out)
        print(f"{n_rows} rows scrubbed -> {out}")
        for name, n in counts.items():
            print(f"  {name}: {n}")
        return 0
    return 2


def _bench(args) -> int:
    from brewery_ai.hardware import benchmark as bm

    result = bm.benchmark(size=args.size)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
        return 0
    print(f"device: {result['device']}")
    line = f"matmul: {result['matmul_tflops']} TFLOPS"
    if result.get("peak_fraction") is not None:
        line += f" ({result['peak_fraction'] * 100:.0f}% of the {result['catalog_tflops']} TFLOPS catalog peak for {result['gpu_key']})"
    print(line)
    print(f"memory copy: {result['memory_gb_s']} GB/s")
    try:
        print(f"saved to {bm.save_benchmark(result)}")
    except OSError as exc:
        print(f"could not save the benchmark: {exc}")
    return 0


def _stop(args) -> int:
    "Ask a running job to save a checkpoint and stop (the job's own stop file plus SIGTERM)."
    from brewery_ai.jobs.manager import RUNNING, JobManager
    from brewery_ai.paths import find_project_root
    from brewery_ai.project import Project

    root = Path(args.project).expanduser() if args.project else find_project_root()
    if root is None:
        print("not inside a Brewery project")
        return 1
    project = Project.load(root)
    jm = JobManager(project)
    job_id = args.job
    if not job_id:
        running = [j for j in project.state.jobs if jm.status(j["job_id"], log_lines=0).get("state") in RUNNING]
        if not running:
            print("no running job to stop")
            return 1
        job_id = running[-1]["job_id"]
    try:
        message = jm.stop(job_id)
    except KeyError as exc:
        print(str(exc))
        return 1
    print(message or f"stop requested for {job_id}")
    return 0


def _status(args) -> int:
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.paths import find_project_root
    from brewery_ai.project import Project

    root = Path(args.project).expanduser() if args.project else find_project_root()
    if root is None:
        print("not inside a Brewery project")
        return 1
    project = Project.load(root)
    jm = JobManager(project)
    # A rental that blew its budget and could not be torn down keeps billing: say so
    # whether or not there is a training job to report on.
    for message in jm.rental_warnings():
        print(f"! {message}")
    if args.job:
        record = project.job(args.job)
        if record is None:
            print(f"unknown job {args.job}")
            return 1
        jobs = [record]
    else:
        jobs = project.state.jobs
    for j in jobs:
        st = jm.status(j["job_id"], log_lines=3)
        print(f"{j['job_id']}  {j.get('objective', 'sft')}/{j.get('method')}  {st.get('state')}  step {st.get('step', '-')}/{st.get('max_steps', '-')}  loss {st.get('loss', '-')}")
        if st.get('error'):
            print(f"  {st['error']}")
        if st.get('hint'):
            print(f"  hint: {st['hint']}")
        if st.get('rental_warning'):
            print(f"  ! {st['rental_warning']}")
        if st.get('no_learning_signal'):
            print(f"  ! learned nothing: {st.get('no_learning_signal_reason', 'every group had the same reward')}")
        if st.get('state') in ('crashed', 'stopped') and jm.has_checkpoint(j):
            print(f"  {st.get('state')} with a checkpoint: run 'brewery retry {j['job_id']}' to resume")
    return 0


def _notebook(args) -> int:
    from brewery_ai.remote import notebook as nb

    if args.platform == "colab":
        print("Colab has no official headless API: build the notebook with remote.notebook.build_training_notebook and upload it yourself; use --platform kaggle for a submitted run")
        return 2
    run_dir = Path(args.run_dir).expanduser()
    if not (run_dir / "job.yaml").exists():
        print(f"{run_dir} is not a staged run (no job.yaml)")
        return 1
    slug = args.slug or run_dir.name.lower().replace('_', '-')
    platform = nb.KagglePlatform(args.owner, slug, workdir=run_dir / ".kaggle_kernel")
    if not platform.available():
        print("the Kaggle target needs `pip install kaggle` + credentials (~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY)")
        return 1
    files = nb.stage_payload(run_dir)
    print(f"submitting {run_dir.name} to Kaggle as {platform.kernel_id} ({args.gpu} GPU, timeout {args.timeout:g}s)")
    try:
        job = nb.run_notebook_job(platform, nb.NOTEBOOK_SCRIPT, files, gpu=args.gpu, timeout=args.timeout, poll_interval=args.poll_interval, dest=args.fetch, on_status=lambda s: print(f"  status: {s}"))
    except RuntimeError as exc:
        print(f"notebook job failed: {exc}")
        return 1
    print(f"{job.id}: {job.status}" + (f" ({job.error})" if job.error else ""))
    for art in job.artifacts:
        print(f"  artifact: {art}")
    return 0 if job.status == "succeeded" else 1


def _rent(args) -> int:
    import time

    from brewery_ai.hardware import cost as cost_mod
    from brewery_ai.paths import find_project_root
    from brewery_ai.project import Project
    from brewery_ai.remote.rental import RentalTarget, enforce_rental_budget, spent_usd, watch_rentals
    from brewery_ai.remote.runpod import RunPodError, RunPodProvider

    root = Path(args.project).expanduser() if args.project else find_project_root()
    if root is None:
        print("not inside a Brewery project")
        return 1
    project = Project.load(root)
    rentals = list(getattr(project.state, "rentals", None) or [])

    if getattr(args, "watch", False) and not args.gpu:
        print("watching rentals: the cap is checked every " + f"{getattr(args, 'interval', 30.0):g}s; Ctrl+C to stop")
        watch_rentals(project, interval=getattr(args, "interval", 30.0), on_event=print)
        return 0

    if args.list:
        if not rentals:
            print("no rentals recorded in this project")
            return 0
        enforce_rental_budget(project, on_event=print)  # the cap is checked each time the project is inspected
        for r in rentals:
            cap = r.get("budget_usd")
            cap_txt = f"  spent ${spent_usd(r):.2f}/${float(cap):.2f}" if cap is not None else ""
            print(f"{r.get('instance_id', '?')}  {r.get('gpu', '?')}  ${float(r.get('hourly_cost') or 0):.2f}/h  {r.get('state', '?')}  {r.get('created', '')}{cap_txt}")
        return 0

    if args.terminate:
        try:
            RunPodProvider().terminate_id(args.terminate)
        except RunPodError as exc:
            print(f"could not terminate {args.terminate}: {exc}")
            return 1
        for r in rentals:
            if r.get('instance_id') == args.terminate:
                r['state'] = 'terminated'
        project.state.rentals = rentals
        project.save()
        print(f"terminated {args.terminate}")
        return 0

    if not args.gpu:
        print("usage: brewery rent GPU --hours H --budget USD [--spot] [--yes]   (or --list / --terminate ID)")
        return 2
    if args.hours is None or args.budget is None:
        print("renting needs --hours and --budget: the estimate must fit the hard spending cap")
        return 2
    estimate = cost_mod.cost_usd(args.gpu, args.hours)
    if estimate is None:
        print(f"the catalog has no rental price for {args.gpu}; pass a catalog GPU key (rtx4090, a100_80, h100, ...)")
        return 2
    if estimate > args.budget:
        print(f"estimated ${estimate:.2f} for {args.hours:g}h of {args.gpu} is above the ${args.budget:.2f} budget; not renting")
        return 2
    max_hourly = args.max_hourly if args.max_hourly is not None else args.budget / max(args.hours, 1e-9)
    print(f"about to rent {args.gpu} for up to {args.hours:g}h: ~${estimate:.2f} at ${estimate / max(args.hours, 1e-9):.2f}/h, hard cap ${args.budget:.2f}")
    if not args.yes:
        print("not renting: pass --yes to confirm the spend")
        return 2
    enforce_rental_budget(project, on_event=print)  # settle any rental that already reached its cap
    try:
        provider = RunPodProvider()
        instance = provider.provision(gpu=args.gpu, spot=args.spot, max_hourly=max_hourly)
    except RunPodError as exc:
        print(f"rental failed: {exc}")
        return 1
    record = {
        "instance_id": instance.instance_id,
        "provider": instance.provider,
        "gpu": args.gpu,
        "hourly_cost": instance.hourly_cost,
        "budget_usd": args.budget,
        "hours": args.hours,
        "spot": bool(instance.spot),
        "host": instance.spec.host,
        "port": instance.spec.port,
        "user": instance.spec.user,
        "key": instance.spec.key,
        "state": "running",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "started_at": time.time(),
    }
    project.state.rentals = rentals + [record]
    compute = project.state.compute
    compute.kind = "ssh"
    compute.ssh = instance.spec.to_dict()
    compute.provider = instance.provider
    compute.remote_root = None
    compute.prepared = False
    project.save()
    target = RentalTarget(instance, provider, budget_usd=args.budget)
    print(f"rented {instance.instance_id} ({target.label}) at ${instance.hourly_cost:.2f}/h; budget ${args.budget:.2f}")
    print(f"ssh: ssh -p {instance.spec.port} -i {instance.spec.key} {instance.spec.user}@{instance.spec.host}")
    print("the project now uses this server; stop the meter with: brewery rent --terminate " + instance.instance_id)
    print("the budget cap is checked on job status calls and `brewery rent --list`; the pod is terminated when it is reached")
    if getattr(args, "watch", False):
        print("watching rentals: the cap is checked every " + f"{getattr(args, 'interval', 30.0):g}s; Ctrl+C to stop")
        watch_rentals(project, interval=getattr(args, "interval", 30.0), on_event=print)
    return 0


def _retry(args) -> int:
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.paths import find_project_root
    from brewery_ai.project import Project

    root = Path(args.project).expanduser() if args.project else find_project_root()
    if root is None:
        print("not inside a Brewery project")
        return 1
    project = Project.load(root)
    jm = JobManager(project)
    if args.job:
        record = project.job(args.job)
        if record is None:
            print(f"unknown job {args.job}")
            return 1
        targets = [record]
    else:
        targets = jm.preempted_jobs(max_retries=args.max_retries)
        if not targets:
            print("no crashed or stopped job with a checkpoint to resume")
            return 0
    resumed = 0
    for record in targets:
        used = jm.resume_preempted(record["job_id"], max_retries=args.max_retries, on_event=print)
        if not used:
            print(f"{record['job_id']}: nothing to resume (not crashed, no checkpoint, or the retry cap is reached)")
        else:
            resumed += 1
    return 0 if resumed else 1


def _doctor(args) -> int:
    from rich.console import Console

    from brewery_ai.hardware.probe import probe
    from brewery_ai.settings import load_settings

    con = Console()
    con.print(f"[bold]Brewery {__version__}[/] · Python {sys.version.split()[0]}")
    if getattr(args, "fix", False):
        from brewery_ai.doctor import fix_environment

        for message in fix_environment():
            con.print(f"[cyan]fix[/] {message}")
    settings = load_settings()
    if settings.backend:
        from brewery_ai.backends.base import BackendError
        from brewery_ai.backends.presets import make_backend

        try:
            make_backend(settings.backend).check()
            con.print(f"[green]✓[/] guiding AI: {settings.backend.preset} / {settings.backend.model}")
        except BackendError as exc:
            con.print(f"[red]✗[/] guiding AI: {exc}")
    else:
        con.print("[yellow]![/] no guiding AI configured yet (run `brewery setup`)")
    try:
        from huggingface_hub import get_token

        con.print("[green]✓[/] Hugging Face token found" if get_token() else "[yellow]![/] not logged in to Hugging Face (needed for gated models and uploads)")
    except Exception:
        pass
    hw = probe(with_torch=True)
    gpus = hw.get("gpus") or []
    con.print(f"{'[green]✓[/]' if gpus else '[yellow]![/]'} GPUs: " + (", ".join((f"{g['name']} ({g['vram_gb']} GB)" if g.get('vram_gb') is not None else f"{g['name']} (unified memory)") for g in gpus) or "none — training will run on a rented server"))
    torch = hw.get("torch") or {}
    con.print(f"  PyTorch: {torch.get('version') or 'not installed'}" + (" (CUDA ok)" if torch.get("cuda_available") else ""))
    con.print(f"  RAM {hw.get('ram_gb')} GB · free disk {(hw.get('disk') or {}).get('free_gb')} GB")
    from brewery_ai.hardware.probe import gpu_power_state

    for row in gpu_power_state():
        names = [n for n in row["throttle_names"] if n != "idle"]
        if "power cap" in names:
            con.print(f"[yellow]![/] GPU {row['index']} is power-capped ({row['power_draw_w']} W of {row['power_limit_w']} W, {row['temp_c']} C): plug in the charger and set the power plan to best performance")
        if "hardware thermal" in names or "software thermal" in names:
            con.print(f"[yellow]![/] GPU {row['index']} is thermally throttled ({row['temp_c']} C): improve airflow or lower the ambient temperature")
    from brewery_ai.hardware.kernels import kernel_warnings

    for warning in kernel_warnings():
        con.print(f"[yellow]![/] {warning}")
    from brewery_ai.doctor import python_headers_status, triton_cache_status

    headers = python_headers_status()
    if headers["found"]:
        con.print(f"[green]✓[/] Python headers: {headers['path']}")
    else:
        con.print(f"[yellow]![/] Python development headers missing ({headers['reason']}): needed to build Triton or FlashAttention from source")
    cache = triton_cache_status()
    if cache["writable"]:
        con.print(f"[green]✓[/] Triton cache: {cache['path']}")
    elif cache.get("fallback"):
        con.print(f"[yellow]![/] Triton cache {cache['path']} {cache['reason']}: the workers will use {cache['fallback']}")
    else:
        con.print(f"[yellow]![/] Triton cache {cache['path']} {cache['reason']}: Triton compiles kernels on first use and needs a writable cache")
    from brewery_ai import model_profiles as MP

    _results = MP.lint_profiles()
    _bad = [r for r in _results if not r["ok"]]
    if _bad:
        con.print(f"[yellow]![/] model profiles: {len(_bad)} of {len(_results)} failed schema lint ({', '.join(r['profile'] for r in _bad)})")
    else:
        con.print(f"[green]✓[/] model profiles: {len(_results)} valid")

    from brewery_ai.train.export import llama_cpp_status

    gguf = llama_cpp_status()
    if gguf["found"]:
        con.print(f"[green]✓[/] llama.cpp: {gguf['dir']}" + ("" if gguf.get('quantize_built') else " (llama-quantize not built: GGUF export needs `cmake --build llama.cpp/build --target llama-quantize`)"))
    else:
        con.print("[yellow]![/] llama.cpp not found: GGUF export needs a checkout - clone it into LOCALAPPDATA/Programs/llama.cpp or C:/Program Files/llama.cpp (or ~/llama.cpp), then set LLAMA_CPP (`setx LLAMA_CPP C:/path/to/llama.cpp`)")
    con.print("[bold]Ready to train[/]: fix the ! lines above, or run `brewery setup` if the guiding AI is missing.")
    if not getattr(args, "fix", False):
        con.print("Tip: `brewery doctor --fix` applies safe fixes (config dir, Triton cache dir, llama.cpp checkout/build).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
