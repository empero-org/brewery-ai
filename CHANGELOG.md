# Changelog

## 2.0.0 - 2026-12-31 - exact resume, rental deadlines, safe transfers, and reproducible fixes

**Added**
- Checkpoints now have a versioned history ledger (`profile:base@N.n.n`) with atomic,
  fsynced writes, current/released pins, pruning protection, custom-loop and standard
  Trainer integration, and `brewery checkpoint list|promote` commands.
- Successful `brewery push` uploads now persist a `published_in` back-reference in the
  project's `publications.json` and the run's `publication.json` (Hub id, URL, revision,
  timestamp), without mutating shipped profile YAML.
- Model profiles now carry a machine-readable `primary_category`; shipped profiles are
  categorized, `brewery profiles search --category` filters them, and
  `brewery profiles export` writes the deterministic all-profiles catalog.
- `runtime.preview: true` now records a lightweight pre-training preview manifest and
  ledger entry before training, without loading or copying model weights; resume skips it.
- Community profiles now pass a moderation gate (category, summary, license, variants,
  guidelines/pipeline) before installation; every proposal is archived once per content
  hash with its verdict, and legacy profiles without a category load with a warning.
- `brewery etf select` now performs active data selection: quality scoring, optional
  student-loss ranking, diversity-aware selection, optional regeneration, and a JSON
  selection manifest with the policy and dataset hash.
- GRPO now supports reward-shaping presets (`token_f1`, `format_floor`) and
  `brewery verifier audit` reports empty-response false positives, format sensitivity,
  reward variance, and labelled accuracy/precision/recall by domain.
- Adapter exports now run an adapter audit (declared base model and non-trivial delta
  norm) before merge/export, record the result in the export manifest/report, and fail
  merge exports on audit errors.
- Added a `gpu` pytest marker and real-GPU integration tests for QLoRA train/eval,
  embedding stage chaining (`init_from`), image LoRA resume, and vLLM full-model eval.
- CI tools (ruff, build, pip-audit and dependencies) now install from the hash-locked
  `requirements/ci-tools.txt`; gitleaks is verified with a pinned SHA-256; pip-audit
  runs with `--strict`.

**Fixed**
- Standard Trainer resume now accepts Hugging Face's `rng_state.pth` (`cpu`/`cuda` keys),
  QLoRA stores 4-bit payloads in `uint8` instead of doubling memory with bf16, and
  eval/test load QLoRA bases in 4-bit instead of offloading the full bf16 model.
- Evaluation no longer silently truncates suites to 64 items (`--max-items` is explicit),
  skips the transformers model load in vLLM mode, reports vLLM finish/truncation metadata,
  creates output parent directories, and records suite/truncation counts in the summary.
- Image LoRA training now resumes exact LoRA/optimizer/scheduler/RNG state and protects
  ledger-pinned checkpoints; embedding `init_from` is honored and embedding adapters now
  save their tokenizer so stage chaining works; vLLM eval serves a full fine-tune's
  `final/` weights instead of the base model; MLX rejects unsupported
  `--resume`/`init_from` instead of silently restarting.
- GRPO keeps earlier assistant turns in multi-turn prompts, protects ledger-pinned
  checkpoints during pruning, and numeric exact-match compares numeric values (`42` == `42.0`).
- Active selection scores assistant/trainable text rather than the whole prompt, uses an
  incremental heap for diversity selection instead of O(n²) rescans, and uses `seed` for
  deterministic tie-breaking.
- Plain adapter exports now fail on adapter-audit errors and still run the disk-space check;
  data paths resolve consistently across estimate, preview, training, and staging; multi-stage
  `brewery chain --resume` resumes each stage.
- Community profile archives sanitize family names, `build_job` cannot recurse forever on a
  failing fallback, preview manifests fsync their parent directory, and embedding/image
  loaders pass HF tokens/remote-code flags.
- GRPO and embedding checkpoints now restore full-model/adapter weights, optimizer,
  scheduler, RNG, and sampler state; incomplete, corrupt, or marker-only checkpoints are
  rejected and fsynced before the completion marker is installed. Resume validates an
  explicit epoch/prompt or sampler cursor plus a run-configuration fingerprint, so changing
  epochs, batch size, or other training semantics cannot silently resume incorrectly.
  GRPO has bounded save intervals/retention, explicit no-learning-signal reporting, and
  NaN/Inf guards. Full-model reference setup no longer attempts an unaffordable deepcopy.
- Metered rentals terminate on pre-call breaches as well as deadline breaches, fail closed
  on malformed records, and persist teardown errors. SSH `put`/`get` have native timeouts
  and process-group cleanup; downloads reject unsafe paths/archive members, use
  collision-safe staging, and replace local paths with rollback instead of stale merges.
- Codegen requires exact, readable Python patch headers, uses locked atomic downloads with
  expiring per-version failure markers, filters multiarch include paths by matching version,
  supports explicit no-download preparation and Windows locking, and honors worker-specific
  CPATH/cache settings. `doctor --fix` pins llama.cpp to a reviewed commit, verifies existing
  checkouts against it, and timeouts all commands.
- The test suite now runs green on a clean machine: training-argument construction sets
  `use_cpu` for any precision on CPU-only boxes (transformers rejects bf16 without a
  bf16 GPU unless `use_cpu` is set), the codegen header tests derive the Python version
  from the running interpreter instead of assuming 3.12.3, and the Blackwell-format
  capability checks can state QAT availability explicitly instead of probing the installed
  torchao. `Pillow` and `pytest-timeout` join the dev dependencies so a fresh
  `pip install -e ".[dev]"` collects the whole suite.
- KTO no longer trains undesirable answers as desirable: a numeric `label` (`0.0`/`1.0`, as
  the docs described) was dropped on load and a missing label counted as good. `0`/`1` and
  `0.0`/`1.0` are now read as booleans, other values are reported as `bad_label`, and KTO
  skips records without a usable label (`skipped_unlabelled`) instead of guessing.
- Installing the training packages from a session picks a PyTorch build that matches the
  NVIDIA driver, and a CUDA build on Windows, where PyPI's default wheels are CPU-only.
- The Kaggle notebook and the missing-packages hint install Brewery from GitHub; they named
  a PyPI package that does not exist.
- `brewery models --modality embedding` lists the embedding models.
- Release tags also publish to PyPI through trusted publishing, without a stored token; the PyPI
  page gets absolute links and the PyPI install command.

**Changed**
- Brewery 2.0.0 is released under the **Empero Research License v1.0** (free for non-commercial research use;
  commercial use needs a written commercial licence from Empero), replacing the previous Brewery License.
- Tag releases wait for the complete reusable CI quality gate before building/publishing;
  branch coverage is enabled with the existing 65% gate.
- The CPU slow CI job runs `slow and not gpu`; run GPU coverage explicitly with
  `pytest -m gpu`.
- Brewery 2.0.0 is the first release of this line published via the GitHub release workflow; release artifacts exclude internal
  audit, planning, and calibration files.

## 0.4.0 - 2026-12-23 - GRPO learns, the spending cap holds, and the trust issues are fixed

**Fixed**
- **GRPO had never learned anything.** Every GRPO run on the DGX Spark read `advantage_mean: 0.0`, `kl: 0.0`, `loss: -0.0` and still reported `state: completed`. The cause was in the run logs: the job asked for a callable verifier (`grpo_verifier:score`) whose module did not exist, so every rollout scored 0.0 - and a constant reward makes the group-relative advantage identically zero. The completions were correct; only the reward was missing. A callable verifier that cannot be loaded now stops the run instead of silently scoring 0.0, and a run where no group ever varied is reported as having learned nothing.
- **The KL penalty had its sign flipped.** The guard used `ref - policy` instead of `policy - ref`, so a policy that had drifted away got a *negative* penalty: the documented reward-hacking guard rewarded the drift it was meant to prevent.
- **`kl_beta` was a no-op.** The runner never passed a reference model, so the KL was always exactly 0.0 and a job YAML saying `kl_beta: 0.04` was a lie. The runner now builds the reference policy - for a LoRA run the model with the adapter switched off, which is the starting policy and costs no extra memory - and the metrics say whether a reference was there at all (`kl_active`).
- **The rental budget cap could not stop a paying pod.** The teardown called `terminate_id` while the provider protocol declares `terminate(instance)`, so a protocol-conformant provider raised `AttributeError`, the exception was swallowed, and an over-budget pod kept billing - with the user never told. The cap now works through the protocol, a failed teardown is recorded on the rental and shown by `brewery status`, `kind: "rental"` survives a save/load round trip (it used to fall back to a local target, so a job meant for a rented GPU trained on the laptop), and a job now runs against the metered target instead of a plain SSH box.
- **`brewery push --public` published to the internet with no confirmation.** It needs `--yes` now. `--public` into an existing private repo used to stay private in silence - it is made public now, and says so. A read-only token used to escape as a raw `huggingface_hub` traceback; it exits with a message. A licence file that could not be downloaded is named in the export report instead of only in the log.
- **A rental estimate was inflated ~10x on the wrong hardware.** The calibration factor was global, so a factor measured on a GB10 was applied to an H100. The factor is scoped to the device it was measured on.
- **Nothing checked the free space before a big write.** `shutil.disk_usage` appeared only in the doctor report. A model download and a full or merged export are checked now - a 70B model needs ~141 GB, and this box has 128.9 GB free, so it is refused with a sentence instead of a half-written cache.
- **Two training jobs could share one GPU without a word.** On a unified-memory box that is a host OOM, not a worker crash. A second local job now warns loudly (the job still starts - the user asked for a warning, not a refusal).

**Added**
- `reward_spread` and `kl_active` in the GRPO metrics, so `kl: 0.0` can be read as "no drift" or "no reference".
- `no_learning_signal` in the run report: a GRPO run in which every group had the same reward says so instead of being filed under "completed".
- `hardware/disk.py`: the free-space check behind the download and export guards.
- **Local guiding models could not call tools.** The system prompt told the model to "say in one short line what you're about to do" while the text-mode tool protocol said "reply with one block per call and nothing after it". The model tried to satisfy both, burned its whole token budget reasoning about the conflict, and never emitted the call. The text-mode prompt now says the block must come first and overrides the conflicting instruction. Measured against a local model with the real system prompt: **8 % -> 88 %** tool calls (2/24 -> 21/24), median completion tokens **400 -> 184**.
- **A safety net for models that still describe instead of act** (`agent/tool_nudge.py`): a reply that promises an action ("I'll check the hardware now") triggers one corrective turn naming the available tools and the exact format. The detector matches a promise to *act* against the verbs the tools use, so ordinary prose is left alone.
- **The guided session died when the request outgrew the model's context window.** A local llama.cpp server with an 8k window rejected the request with a raw error. `ContextOverflowError` is now raised for context-size rejections, the agent compacts the conversation and retries, and the history budget is checked *inside* the tool loop (where tool results pile up) as well as between user turns.
- **GRPO advantages were not exactly zero-mean per group.** Centring the rewards in float32 lost the low bits of `r - mean` when the rewards were large and the spread small; dividing that error by the small std amplified it to ~1e-4. Now centred in float64. (Found by the Hypothesis property test.)
- **`settings.default_level` was dead** — declared but never read, so the level prompt appeared on every new project.
- **Eval summaries now say when a run failed only on truncation.** `pass_rate 0.33 is below the threshold` used to hide the fact that two of three items had hit `max_new_tokens`; the summary reports `failed_only_on_truncation` and the gate reason names the cause and the two ways out.
- **`brewery doctor` reports two host prerequisites it used to miss**: the Python development headers (Triton and FlashAttention compile against `Python.h`) and the Triton kernel cache directory, which must be writable. `doctor --fix` creates the cache directory when missing.

**Added**
- **`settings.context_budget_tokens`** now works (it was declared and never read). Set it to your server's window (`context_budget_tokens: 8192`) and Brewery keeps the conversation inside it instead of being rejected.
- `brewery doctor --fix` also creates the Triton cache directory.
- The `ui/repl.py` and `ui/setup.py` paths are covered by tests (they were at 0 %).

**Changed**
- **The install command now works for a new user.** The README pointed at a private repository that needs an account; the public upstream on GitHub is the primary command now, with this fork as a clearly-labelled checkout route. `brewery-ai` is not on PyPI yet.
- **The licence wording now matches the licence.** The Brewmaster's system prompt called Brewery "an open-source tool", but the licence is source-available (MIT below a USD 2M/month revenue threshold). It now says "source-available", and a test keeps the prompt, the docs and the packaging metadata in step.
- **The CI dependency audit is blocking** and audits the package's own runtime tree instead of its own tooling, so a real finding fails the build instead of hiding behind pip's advisories. The current tree is clean; the secret scan also runs clean.
- The local, no-API-key way to run the guiding AI (llama.cpp, Ollama, LM Studio) is documented with the exact steps and the honest caveats.

**Verified on a DGX Spark (GB10, sm_121, 121.6 GB)** with a local Q8_K_XL model: the guided session calls `detect_hardware`, `list_base_models` and `get_model_details` in sequence, and a multi-turn session that used to die now compacts and continues.

## 0.3.4 - 2026-12-21 - Qwen-Image-Edit, rent --watch, property tests, CI hardening

**Added**
- **Qwen4 MoE** profile (`Qwen/Qwen4-35B-A3B`, Apache-2.0, 56.8B total / 3B active, 1M context):
  multimodal `Qwen4MoeForConditionalGeneration` loading (`auto_class: image_text_to_text`) and
  `tokenizer_subfolder: tokenizer-compat` support in `train/model.py`; FP8 variant added for
  121 GB unified-memory GPUs (the bf16 checkpoint OOMs on a GB10).
- **Qwen-Image-Edit** support: new `qwen_image_edit` profile (`Qwen/Qwen-Image-Edit`, Apache-2.0, 20B DiT +
  Qwen2.5-VL text encoder), `QwenImageEditPipeline` / `QwenImageTransformer2DModel` dispatch in
  `train/image.py`, RGB VAE input, 2-value `encode_prompt`, and the `[target | source]` DiT layout
  (no `img_mask`, target block scored) for ETF `image_edit` pairs.
- **Generic model resolution**: any unlisted Hugging Face text model id gets a conservative profile
  built from Hub metadata + `AutoConfig` + tokenizer (`models/generic.py`), with licence mapping,
  chat-format detection, common LoRA targets and `defaults.yaml` guidelines. Curated profiles still win.
- **Vision coverage tests** (`tests/test_vision_coverage.py`): the original README families stay
  present, recommended, licensed and LoRA-capable; the guided phases remain the front door.
- **Try-this-first sample** (`examples/try_this_first.jsonl` + `examples/README.md`).
- `brewery rent --watch [--interval]`: foreground supervisor (`remote/rental.py::watch_rentals`) that
  enforces the spending cap until no running rental remains.
- `brewery doctor --fix`: creates the per-user config dir and clones/builds llama.cpp when missing
  (`doctor.py`), with first-run smoke tests (`tests/test_first_run_smoke.py`).
- Property-based tests (`hypothesis` in `dev`): RL/preference losses and ETF normalization/JSONL
  round-trips.
- `docs/privacy.md` (local files, what leaves the machine, opt-out), `SECURITY.md`, `CONTRIBUTING.md`,
  `.pre-commit-config.yaml`, `.github/dependabot.yml`.
- CI: single fast-suite job with a 65% coverage gate, Python 3.10/3.12 compatibility subset, pinned
  action SHAs, read-only token permissions, advisory `pip-audit`, pinned `gitleaks` secret scan.
- `mypy` now checks `tests/` too (`mypy_path = "src"`).

**Fixed**
- Quark remote-code generation now disables KV caching for affected profiles; cached generation could produce wrong continuations even with a correct adapter. Held-out repetition evaluation improved to 199/200 exact matches after the fix.
- Publishing tests now cover packaging, model-card/licence rendering, private and public uploads, login/token failures, and the SSH shutdown reminder with mocked workers; `publish.py` coverage rose from 29% to 81%.
- Text-protocol tool calls use the same confirmation gates as native calls: a denied `rent_gpu` block has no side effects. DPO reference scores are recomputed for each run after weight changes; the DPO loss is checked against an independent formula.
- Render cache key hashes data file contents and tokenizer content (same-size/same-mtime edits and tokenizer template changes now invalidate); `status.json` records loaded `model_dtypes`; README/docs install and rental wording corrected; deny tests extended to `start_training`, install and synthetic generation.
- Confirmation-gate deny paths covered by permanent tests (`tests/test_confirmation_gates.py`): denying `rent_gpu`/`upload_to_hf` has no side effects, duplicate denied calls do not provision, changed parameters re-prompt.
- `grpo_advantage` returned `NaN` for `group_size=1` (unbiased std of one sample); one-sample groups
  now get advantage 0.
- `docs/install.md` broken code fences fixed; the README Roadmap now ticks the 38 delivered tasks and
  carries a status banner; README gains a verified-on-hardware table.

**Verified on the GB10 (DGX Spark)**
- Qwen-Image-Edit real weights (`Qwen/Qwen-Image-Edit`): 2-step LoRA on two `image_edit` pairs
  (512px, bf16), loss 0.00101, 39.67 GB peak, 46 MB adapter saved, previews rendered.
- Generic profile: `HuggingFaceTB/SmolLM2-360M-Instruct` resolved without a shipped profile,
  2-step LoRA on `examples/try_this_first.jsonl`, loss 2.30, adapter saved; `brewery test` and
  `brewery export` also verified on that run.
- Original-vision family: `Qwen/Qwen3-0.6B` 2-step LoRA on `examples/try_this_first.jsonl`,
  loss 2.71, adapter saved.
- Original-vision families: `Qwen/Qwen3.5-0.8B` (loss 2.07) and `google/gemma-4-E2B-it`
  (loss 5.77) 2-step LoRA; Gemma 4 now uses eager attention because its audio tower rejects SDPA.
- Qwen4 MoE: `Qwen/Qwen4-35B-A3B-FP8` 2-step LoRA, loss 1.87, 37 MB adapter on the GB10
  (the bf16 checkpoint OOMs on 121 GB; FP8 fits).

**Verification:** ruff clean, mypy clean, fast suite 912 passed / 3 skipped (coverage 66.47%), slow 32 passed.

## 0.3.3 - 2026-12-21 - DGX Spark round 23: ruff + mypy in CI, MoE/hybrid/liger verified, sshd test isolation

**Added**
- `[tool.ruff]` and `[tool.mypy]` in `pyproject.toml`; `ruff` and `mypy` are in the `dev` extra and run in CI (`lint` and `typecheck` jobs). ruff: 0 findings; mypy: 0 errors on 105 files.
- `brewery train` warns when a model profile's required package (e.g. `flash-linear-attention` for Qwen3.5) is not installed on the training machine, instead of silently falling back to the slow PyTorch path.

**Fixed**
- 207 ruff findings (import order, unused imports, `zip(strict=)`, exception chaining, ambiguous names, loop-variable binding, `Image.Resampling.BICUBIC`, a shadowed duplicate test, a `# type:[arg-type]` typo).
- 151 mypy errors (Optional narrowing, SDK event unions, dynamic attributes).
- `tests/test_ssh_sshd_e2e.py` wrote the real `~/.ssh/known_hosts` (ssh expands `~` from the passwd entry, not `$HOME`); it now uses a temp `UserKnownHostsFile`.

**Verified on the GB10 (DGX Spark)**
- Qwen3.8-2B-Distill (hybrid linear attention): 2-step LoRA + `brewery test` OK.
- OLMoE-1B-7B-0924-Instruct (MoE, 64 experts): 2-step LoRA OK (community profile).
- `liger: true` with liger-kernel 0.8.7: 2 steps, no fallback warning.
- Cheap paths: upgrade 0.3.2 -> 0.3.3, broken-profile validate, telemetry sample, setup/chat without a key, `brewery new`, `propose_training_config`.

**Verification:** ruff clean, mypy clean, fast suite 906 passed / 3 skipped, slow 24 passed.

## 0.3.3 - 2026-12-20 - DGX Spark round 22: eval gates, chain, cpt, dpo variants verified

**Verified on the GB10 (no code changes)**
- `brewery eval run`: pass gate (rc 0), fail gate (rc 2), baseline regression gate (rc 2) and baseline pass (rc 0).
- `brewery chain` sft -> dpo with `init_from`: both completed; `results.json` `started_from` is the resolved merged path.
- `cpt` and the DPO variants (simpo, ipo, label_smoothing, sft_weight): completed.

## 0.3.3 - 2026-12-20 - resume metrics duplicate

**Fixed**
- `metrics.jsonl` repeated the last step: the trainer's train-end log event repeats the last `global_step` with no loss, and the callback wrote it as another row (a resumed run showed the checkpoint step twice). `MetricsCallback` now tracks the last written step (seeded from the file after the resume truncation) and skips a log event with neither `loss` nor `eval_loss` at that same step.

## 0.3.3 - 2026-12-19 - DGX Spark round 20 (audit sweep)

**Fixed**
- autofit ignored the `gradient_checkpointing` override: `build_job` sized the micro batch from the profile default.
- `auto_batch_size` silently did nothing for DPO/ORPO/RM/KTO: `apply_auto_batch` passed the raw rendered objects to the objective collators; `_probe_features` now converts them to collator-ready dicts.
- `watch --follow` never exited on a crashed run: `stale` and `crashed` are now terminal and `watch` returns 1 for them.

## 0.3.3 - 2026-12-19 - DGX Spark round 19 (Low findings sweep + GPU smoke test)

**Fixed**
- `brewery estimate` no longer claims "from the data file" when `data.train` is a directory.
- `data.num_train` / `data.num_eval` are honoured: the runner caps the rendered train/eval items to the configured counts.
- `eval_steps` / `best_checkpoint` / `early_stop_patience` without eval data now warn at build time and at run time.
- `brewery test` rows carry the prompt string in `prompt`; `test --out` writes JSONL like `candidates`.
- `brewery watch --follow` flushes each dashboard line.
- Invalid override values in `build_job` are reported in `report["errors"]` as `invalid override: <field>: <reason>` instead of a raw pydantic `ValidationError`.
- Known user-level failures (OOM, auth, disk, ...) print a plain `error:` + `hint:` in the worker log instead of a traceback.
- `lora.quant: nvfp4` falling back to nf4 is recorded in `status.json` and `results.json`.
- `attn_implementation` is rejected at validation time when this GPU cannot run it (e.g. `flex_attention` on consumer Blackwell).
- New `runtime.deterministic` flag: sets `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`; LoRA init is seeded before `apply_lora` so two deterministic runs are bitwise identical.

## 0.3.3 - 2026-12-19 - DGX Spark open findings 1-5

**Fixed**
- A truncated checkpoint (trainer_state.json present, adapter cut short) was picked by `latest_checkpoint` and died with a `SafetensorError`; `_checkpoint_complete` now opens the safetensors header.
- A host OOM kill left `status.json` at `training` with no error; `read_status` marks `loading_model`/`saving` stale too and records an error/hint; `brewery status` prints it.
- `auto_batch_size` rewrote `grad_accum` without recording it; `apply_auto_batch` returns the change and `run_text` writes it to `results.json` as `auto_batch`.

## 0.3.3 - 2026-12-19 - DGX Spark round 18 (roadmap sweep fixes)

**Fixed**
- `training_arguments` only set `metric_for_best_model="eval_loss"` when `best_checkpoint` was on, so `early_stop_patience > 0` without `best_checkpoint` failed at the first eval.
- Embedding `export --merge` loaded `AutoModelForCausalLM`; it now uses `AutoModel`, takes the tokenizer from the base model when `final/` has none, and copies `embedding_config.json`.
- Plain adapter export copies `embedding_config.json` when present.
- `profiles template` omitted `layers`, `hidden`, `intermediate`, `heads`, `kv_heads`, `head_dim`, `vocab`.
- `validate_job` rejects unknown `compile_mode` values against `COMPILE_MODES`.

## 0.3.3 - 2026-12-19 - DGX Spark round 16 (optimisation sweep)

**Changed**
- `build_job` turns `gradient_checkpointing` off when the same micro batch still fits without it (<= 80% of GPU memory): ~20-28% throughput (GB10: 0.6B 2439 -> 2932 tok/s, 14B 269 -> 358). An explicit override still wins.
- `torch.compile` is skipped with a warning when a step is below 1000 tokens (`COMPILE_MIN_TOKENS_PER_STEP`).

**Fixed**
- High: `brewery estimate` NameError (`sample_tokens` was renamed to `tokens_per_sample`).
- Medium: `classify_error` filed a CUDA-graph failure under `nan` because the path `/home/nancy/...` contains "nan"; it now has a `compile` branch and the NaN check uses a word boundary.
- Medium: `estimate_sample_tokens` returned None for a file whose rows `iter_records` drops; it now falls back to the raw JSON lines.

## 0.3.3 - 2026-12-18 - DGX Spark round 13: single relaunch on retry, shared estimate shape, embedding max_steps, resume metrics truncation

**Fixed**
- High: brewery retry after brewery stop launched up to max_retries workers at once (status() kept reporting the stale terminal stopped state while the relaunched worker was alive). status() now reports queued when the worker is alive and status.json is terminal.
- Medium: the pre-flight memory warning and brewery estimate disagreed by up to 30x (the warning called job_shape without sample_tokens). Both now use the shared shape_for_job(job, job_dir), which fills sample_tokens from the training file.
- Medium: embedding jobs ignored optim.max_steps (planned visits came from epochs alone). planned_visits() caps the visits by max_steps and run_embedding_job passes it.
- Medium: resumed embedding and GRPO runs did not truncate metrics.jsonl to the checkpoint step, so the boundary step was written twice. _truncate_metrics_after runs on resume for both loops.
- Low: brewery data stats counted 0 tokens for embedding triplets (anchor/positive/negative were not text keys).
- Low: a missing run directory for test/candidates now reports the directory is not a run directory (no job.yaml) instead of naming job.yaml.
- Low: updated the stale test_retry_cli_reports_when_nothing_to_resume assertion (shipped suite was red).

**Files:** src/brewery_ai/jobs/manager.py, src/brewery_ai/hardware/estimate.py, src/brewery_ai/cli.py, src/brewery_ai/train/runner.py, src/brewery_ai/train/embedding.py, src/brewery_ai/train/infer.py, src/brewery_ai/data/toolbox.py, tests/test_spot_resume_wiring.py, tests/test_config_estimate.py, tests/test_embedding_runner.py, tests/test_data_toolbox.py, tests/test_cli_ergonomics.py, CHANGELOG.md.

**Verification:** compileall clean on src and tests; new tests test_status_reports_a_relaunched_worker_as_queued, test_shape_for_job_reads_sample_tokens_from_the_data_file, test_planned_visits_caps_by_max_steps, test_length_stats_counts_embedding_triplets, test_missing_run_dir_names_the_directory. Local suites still cannot run; Spark re-verification requested.

## 0.3.3 - 2026-12-18 - DGX Spark round 12: nvfp4+compile guard, memory pre-flight warning, GRPO/embedding checkpoints, stopped-job retry, plain errors

**Fixed**
- High: precision nvfp4 with --compile corrupted the loss (first divergence at step 4, final 0.35 vs 0.25 on GB10 / torch 2.14). torch.compile is now skipped for nvfp4 with a warning.
- High: an oversized job on a unified-memory GPU OOM-kills the host with no error recorded. run_text now warns when the estimated peak memory exceeds the GPU memory, and activation_offload logs that it is ~10x slower.
- Medium: GRPO now saves checkpoints at runtime.save_steps (adapter + trainer_state.json) and resumes from the newest one.
- Medium: embedding jobs save checkpoints at runtime.save_steps and resume from the newest one (previously restarted from the base encoder).
- Medium: brewery retry now resumes a stopped job that left a checkpoint (was a dead end: stop then retry refused).
- Medium: corrupt checkpoints, missing run folders, truncated prompts files and invalid UTF-8 print a plain error: ... / checkpoint is corrupt: ... message instead of a traceback.
- Low: a resumed run no longer repeats metrics rows past its checkpoint (metrics.jsonl is truncated to the checkpoint step on resume).

**Notes**
- lora.quant: nvfp4 falls back to nf4 with a warning when the mslk package is missing (the job file then says nvfp4 but the run is nf4).
- precision: nvfp4 training needs ~2x the memory of bf16 and runs ~5x slower on GB10.

**Files:** src/brewery_ai/train/runner.py, src/brewery_ai/train/grpo.py, src/brewery_ai/train/embedding.py, src/brewery_ai/train/metrics.py, src/brewery_ai/train/infer.py, src/brewery_ai/jobs/manager.py, src/brewery_ai/cli.py, tests/test_spot_resume.py, tests/test_metrics.py, tests/test_cli_ergonomics.py, CHANGELOG.md.

**Verification:** compileall clean on src and tests; new tests test_should_retry_preempted (stopped), test_invalid_prompts_file_raises_a_clear_error, test_truncate_metrics_after_drops_rows_past_the_checkpoint. Local suites still cannot run; Spark re-verification requested.

## 0.3.3 - 2026-12-18 - DGX Spark round 11: output-format help text for test and candidates

**Changed**
- Low (round-12 verification): brewery test --out and brewery candidates --out help text now states the format each writes (a JSON array of rows vs JSONL, one row per prompt).

**Files:** src/brewery_ai/cli.py, CHANGELOG.md.

**Verification:** compileall clean on src and tests; help text only.

## 0.3.3 - 2026-12-18 - DGX Spark round 10: estimate minutes under an hour, test output shows the messages sent

**Fixed**
- Low (round-11 verification): brewery estimate prints minutes for any job under an hour (0.3-0.5 min, 30.0-54.0 min) instead of 0.01-0.01 h; the threshold moved from 0.01 h to 1 h via _format_span.
- Low: brewery test rows now include the normalised messages that were sent to the model (alongside prompt, finetuned, base), matching candidates output.

**Files:** src/brewery_ai/cli.py, src/brewery_ai/train/infer.py, tests/test_cli_ergonomics.py, CHANGELOG.md.

**Verification:** compileall clean on src and tests. Local suites still cannot run; the Spark re-runs the focused tests and the estimate/test checks.

## 0.3.3 - 2026-12-18 - DGX Spark round 9: invalid job files print a plain message, config hints, small estimate/prompt polish

**Fixed**
- Medium (round-10 verification, item 6): brewery train with an unknown field or a missing optim.learning_rate now prints invalid job file: ... and exits 1 without a pydantic traceback (runner.run catches ValidationError before its BaseException arm and records the failure in status.json).
- Low: validate_job errors (invalid job: ...) are printed as a plain message with a config status kind and a job-file hint instead of a traceback and the generic training hint.
- Low: brewery estimate shows small token counts in thousands (50.0k tokens) instead of 0.0M tokens.
- Low: a prompt record without messages uses its prompt/text/content string as the user turn (and warns when it has none) instead of sending the dict repr to the model.

**Files:** src/brewery_ai/train/runner.py, src/brewery_ai/train/status.py, src/brewery_ai/train/infer.py, src/brewery_ai/cli.py, tests/test_cli_ergonomics.py, CHANGELOG.md.

**Verification:** compileall clean on src and tests. Local suites still cannot run; the Spark re-runs the focused tests and the train/estimate/candidates checks.

## 0.3.3 - 2026-12-18 - DGX Spark round 8: acceptance-run fixes (flex_attention guard, train-time validation, prompts, CLI exit codes)

**Fixed**
- High (acceptance run, H1): --attn flex_attention crashed at step 0 on consumer Blackwell (sm_120/sm_121) with torch 2.14+ (Inductor FlexAttention decode kernel). attention_support now rejects it there with a clear reason, so resolve_attention falls back to sdpa with a warning.
- Medium (M1): brewery train now validates the job against the model guidelines before starting (validate_job in run()), so runtime.fsdp on one GPU fails with a clear message instead of a transformers traceback.
- Medium (M2): test and candidates accept the same prompt files (JSON array or JSONL), and a record without messages no longer crashes candidates with TypeError: NoneType object is not iterable.
- Medium (M3): brewery estimate prints minutes and 4-decimal dollars for sub-minute jobs, so cross-GPU time/cost differences are visible instead of both rounding to 0.00.
- Medium (M4): brewery retry exits 1 when nothing was resumed.
- Low: num_gpus larger than the visible CUDA devices warns; brewery status with an unknown job prints a message and exits 1; pydantic validation errors and a closed stdin print a plain message instead of a traceback; calibrate ignores unknown keys in the sample log; export --readme reports a missing README clearly; data scrub redacts 7-digit phone numbers like 555-1234.

**Files:** src/brewery_ai/hardware/kernels.py, src/brewery_ai/train/runner.py, src/brewery_ai/train/infer.py, src/brewery_ai/train/export.py, src/brewery_ai/hardware/calibration.py, src/brewery_ai/data/toolbox.py, src/brewery_ai/cli.py, tests/test_attention_kernels.py, tests/test_calibration.py, tests/test_cli_ergonomics.py, tests/test_data_toolbox.py, CHANGELOG.md.

**Verification:** compileall clean on src and tests; the phone regex was exercised with Python 3.12. The local fast/slow suites still cannot run (the Python 3.11 install has no interpreter), so the Spark re-runs the focused tests and the flex_attention/fsdp/retry checks.

## 0.3.3 - 2026-12-17 - DGX Spark round 7: GRPO DAPO crash, chunked-CE loss scaling, hub kernels off

**Fixed**
- High (Spark round 7, finding H1): GRPO dapo crashed with RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn when every reward group was uniform (common early in training or with a weak verifier). grpo_policy_loss returned a plain torch.zeros(()); it now returns policy_logps.sum() * 0.0, a differentiable zero, so a signal-less group is a no-op update instead of a crash.
- Medium (finding M3): runtime.chunked_ce was not loss-equivalent to the stock trainer under gradient accumulation. _ChunkedCETrainer.compute_loss ignored num_items_in_batch; it now scales the micro-batch mean by items in this micro-batch / items in the window (new normalize_window_loss in train/runner.py), matching the stock trainer normalisation.
- Medium (finding M2): transformers 5.27 enables hub kernels by default, so every run downloaded fused layers from huggingface.co and silently swapped the stock kernels. brewery_ai/__init__.py now defaults USE_HUB_KERNELS=NO; set USE_HUB_KERNELS=YES to opt back in. --liger still opts into liger-kernel explicitly.
- Low (test): the job-token check in pid_alive reads os.environ for the current process, because /proc/<pid>/environ is fixed at exec time on Linux and a process that sets its own environment after start looked token-less.
- Tests: DAPO uniform-reward regression (test_dapo_uniform_groups_keep_a_differentiable_zero_loss), window-loss normalisation (test_window_normalisation_scales_a_micro_batch_mean_to_the_window), the RoPE scaling test tolerates the extra keys transformers 5.27 adds, and the Windows-only GGUF path test is skipped off Windows.

**Files:** src/brewery_ai/train/grpo.py, src/brewery_ai/train/runner.py, src/brewery_ai/train/status.py, src/brewery_ai/__init__.py, tests/test_objective_variants.py, tests/test_liger.py, tests/test_long_context.py, tests/test_gguf_preflight.py, CHANGELOG.md.

**Verification:** compileall clean on src and tests. The local fast/slow suites could not run on this machine (the Python 3.11 install lost its interpreter), so the Spark re-runs the focused tests plus the GRPO dapo and chunked_ce runs.

## 0.3.3 - 2026-12-17 - DGX Spark round 6: safer retries and direct-run exports

**Fixed**
- Retry/resume no longer accepts a half-written `checkpoint-*` directory. Local and SSH checks require `trainer_state.json`, and an incomplete newest checkpoint falls back to the newest complete one.
- `brewery bench --json` now always includes `gpu_key`, `catalog_tflops`, `catalog_vram_gb`, and `peak_fraction`; uncatalogued devices use `null` for these comparison fields instead of omitting them.
- `brewery recipe export JOB_ID NAME` can export a direct `train` run by its job ID or run-folder name, even when JobManager never registered it. It searches both `runs/` and direct run folders beside `brewery.yaml`.
- Tests: checkpoint retry fixtures and regressions, unknown-GPU benchmark coverage, and direct-run recipe export.

## 0.3.3 - 2026-12-17 - DGX Spark round 4: compiled training with the token counter, compiled resume keys

**Fixed**
- Compiled training (`compile: true`) no longer crashes with `AttributeError: 'NoneType' object has no attribute 'sum'` in the trainer's token counter. `NoPadMaskCollator` hands an all-ones batch to the model with `attention_mask: None` so a compiled forward takes its no-mask path; the trainer's `_track_num_input_tokens` then called `.sum()` on None. The shared trainer subclass now gives the counter an all-ones mask for that batch (every token in an all-ones batch is real), so `tokens_per_s` stays real on compiled runs too.
- Compiled resume no longer warns about hundreds of `_orig_mod.` missing keys and plain unexpected keys: the shared trainer subclass loads a checkpoint into the unwrapped model, so the adapter is restored through PEFT's adapter loader.
- Tests: 2 more in `tests/test_dgx_spark_fixes.py`.

## 0.3.3 - 2026-12-17 - DGX Spark round 3: calibrate text output, estimate notes

**Fixed**
- `brewery calibrate` text output no longer crashes with `KeyError: 'over_predicted'` on a log that holds only older-basis (v1) samples; it says there are no samples on the current basis yet and how many older ones were ignored.
- `brewery calibrate` shows `N older sample(s) ignored` when the log mixes v1 and v2 samples, and its `by model` lines count only current-basis samples (the factors already did).
- `brewery estimate` prints the memory estimate notes (e.g. `note: activations and logits are sized for ~111-token samples (the data file's long rows), not the 1024-token limit.`).
- Tests: 3 more in `tests/test_calibration.py`.

## 0.3.3 - 2026-12-17 - DGX Spark second round: real tokens/s, stop, calibration basis, data-sized memory model

**Fixed**
- `tokens_per_s` is real: `TrainingArguments` sets `include_num_input_tokens_seen` (`non_padding` on transformers 5, `True` on 4.x), so the trainer counts the tokens it actually processes; `tokens_per_s_nominal` appears next to it, and the log event that closes a run keeps the last real figure.
- `brewery stop` without a job id finds the latest running job again (it compared against `running`/`queued`, states no job ever has, instead of `manager.RUNNING`).
- Calibration time samples use the real token basis: `record_calibration` takes the trainer's `num_input_tokens_seen` (or the data file's tokens per sample) instead of `num_train * max_seq_len * epochs`, records no time for runs stopped early, and `brewery estimate` caps its token count by `max_steps * effective_batch`.
- Calibration samples carry a basis tag (`basis: v2`); factors and the report use only samples from the current basis, because v1 samples were predicted on the padded max_seq_len basis. Old logs keep their lines and are counted as `legacy`.
- `brewery estimate jobs/<name>/job.yaml` finds the data file next to the job, under the project root, or relative to cwd, and prints a note when it is missing instead of silently assuming full-length samples.
- Memory estimate: activations and logits are sized from the data file's long rows (p95 tokens per sample) instead of assuming every sample fills `max_seq_len`; the 8B seq-2048 micro-8 case estimates ~20.3 GB against 19.32 GB measured (was 53.2 GB), the 0.6B ~4.3 GB against 3.35 GB (was 16.3 GB), the 150M ~3.0 GB against 1.20 GB (was 12.75 GB).
- GGUF export of an architecture llama.cpp has no converter for fails with a plain `llama.cpp cannot convert <model> to GGUF: ... not supported` message instead of a `CalledProcessError` traceback, and removes the merged `gguf_merge/` copy and the partial `.f16.gguf`.
- `build_job` accepts the remaining runtime settings as overrides (`save_steps`, `eval_steps`, `logging_steps`, `save_total_limit`, `num_workers`, `attn_implementation`, `chunked_ce`) instead of rejecting them as unknown settings.
- `brewery eval run --suite <path>` resolves a suite inside the run folder first, then relative to the current directory, with a clear error when neither exists; `expect.contains` and `expect.regex` must be strings and a list is rejected when the suite loads instead of silently scoring 0.
- Tests: `tests/test_dgx_spark_fixes.py` (9 more).

## 0.3.3 - 2026-12-16 - DGX Spark (GB10, sm_121, unified memory) fixes

**Fixed**
- Hardware probe: an nvidia-smi `memory.total` of `[N/A]` (unified-memory GPUs such as GB10) no longer drops the GPU from the list; the size falls back to `torch.cuda.get_device_properties(0).total_memory` and the entry is marked `unified_memory`.
- `brewery estimate` uses the job's real shape (micro batch, gradient checkpointing, packing, GRPO rollouts) instead of always micro_batch=1 / gc=True, and sizes the time from the data file's actual tokens per sample (mean characters / 3.5, capped at max_seq_len) instead of assuming every sample fills max_seq_len.
- Uncatalogued GPUs (GB10, ...) are sized from their own memory with `generic()` in `brewery estimate`, so time and cost estimates work, and calibration records a predicted time for them too, so the time factor can be learned on any GPU.
- `tokens_per_s` in `metrics.jsonl` uses the trainer's real token counter (`state.num_input_tokens_seen`) when available; the padded nominal figure is kept as `tokens_per_s_nominal`.
- GRPO honours `optim.max_steps`.
- `build_job(overrides={"compile": True})` and `compile_mode` are accepted (previously "unknown settings", job built uncompiled).
- llama.cpp discovery finds `llama-quantize` in named build dirs (`build-dgx/bin`, ...), and GGUF conversion puts the checkout's own `gguf-py` on PYTHONPATH so a stale pip `gguf` cannot break it.
- Kernel check accepts `sm_120` SASS for `sm_121` GPUs instead of warning that torch has no kernels.
- Invalid ETF rows are reported by reason (`counts["dropped_records"]`) instead of only `records: 0`.
- New `brewery stop [JOB]` command: asks a running job (default: the latest running one) to save a checkpoint and stop.
- `sentencepiece` added to the `train` extra (needed by llama.cpp's GGUF converter).
- Tests: `tests/test_dgx_spark_fixes.py`; CI matrix lists it.

## 0.3.2 - 2026-12-16 - Audit fixes and device verification (the 2026-12-15 audit)
  
**Fixed**  
- Rentals: the spending cap is enforced on wall-clock spend. Records store `started_at` and  
  `enforce_rental_budget` terminates the pod via the provider when elapsed hours x hourly cost  
  reaches `budget_usd` (checked on every job status poll, `brewery rent --list` and before  
  renting again; `RentalTarget` also accrues elapsed time itself). A failed termination is  
  reported and retried on the next check. Help text no longer advertises a RunPod gpuTypeId.  
- Code verifier: the scratch `brewery-verify-*` dir is removed after every test (it leaked one  
  per test) and the stdout/stderr readers are joined before scoring so large output is complete.  
- Recipes: names are validated on load, save and import (`letters, digits, '-', '_', '.'`), so a  
  recipe file can no longer write outside `recipes/`.  
- GRPO and embedding training honour `brewery stop` (checked every step via a `should_stop`  
  hook), and embedding training no longer overshoots the planned visits with a partial batch.  
- `--auto-batch` now works for DPO/KTO: the probe feeds only model inputs, not the ref log-probs  
  or KTO labels that `model.forward` rejects.  
- Image memory estimate keeps the text-encoder pre-caching peak when gradient checkpointing is off.  
- Job launcher closes the log file handle right after Popen (no leak, no Windows file lock).  
- Bounds: `DPOSettings.beta` (gt 0), `GrpoSettings.rollouts`/`max_samples` (ge 1), `kl_beta` (ge 0).  
- CI matrix lists every test file (added the 11 that only ran on the Windows job).  
- Docs: `docs/compute.md` rental section describes the wall-clock enforcement.  
- Tests: `tests/test_audit_2026_12_15.py`, CLI rental budget tests, slow GRPO/embedding stop  
  tests. Fast suite 811 passed / 10 skipped; slow suite 23 passed.  

- `--auto-batch` never raises the effective batch: the probe is capped at the job effective
  batch and the log line reports the actual value. A real 12 GB GPU run had fitted 64 for an
  effective 8 (changing training dynamics) while claiming the effective batch stayed 8.
- `brewery bench` keeps 4 decimals for tiny CPU results instead of rounding them to 0.0
  (the CPU test failed when two suites ran concurrently).

**Verified on a Windows 11 / RTX 5070 Ti Laptop (12 GB) device, 2026-12-16**

- Fast suite 813 passed / 10 skipped; slow suite 23 passed.
- Wheel and sdist built; `twine check` passes; PyPI name `brewery-ai` is unclaimed.
- Fresh venv: `pip install brewery_ai-0.3.1-py3-none-any.whl` then `brewery doctor` /
  `brewery estimate` work without the train extra (torch reported as not installed).
- Training venv with the wheel: real GPU SFT on Quark-150M-128K-Base (64 samples, LoRA,
  8 steps, loss 2.75, adapter saved), `brewery test` generated with the adapter and
  `brewery export` wrote the adapter package.

- `brewery status` no longer crashes when the worker exits between the pid check and the
  environment read: `pid_alive` treats a vanished process as dead (psutil raises
  `ProcessLookupError` there). Found by the local job-follow test on this device.
- Three log messages and one roadmap line had format strings/quotes replaced by tooling
  placeholders (`@PCT@s`, `@DQ@`); fixed, with a test that sources and docs contain none.
- Fast suite now 815 passed / 10 skipped; slow suite 23 passed.

## 0.3.1 - 2026-12-15 - hardware acceleration and workflow batch  
  
**Verified on real hardware (RTX 5070 Ti Laptop, 12 GB)**  
- GGUF export round-trip: Qwen3-0.6B LoRA SFT to Q4_K_M (0.37 GB, 310 tensors), loaded and  
  generating in `llama-cli`; Windows Release quantize path, `--outfile` convert arg and `.exe`  
  discovery fixed. Documented that `QuarkForCausalLM` is not a llama.cpp architecture.  
- Real GPU runs: reward model (8 steps, loss 0.40, pair accuracy 1.0), KTO (8 steps, loss 0.69),  
  ORPO (8 steps, loss 3.20), GRPO (4 steps, 8 rollouts, per-step metrics in `metrics.jsonl`),  
  embedding (Qwen3-Embedding-0.6B, 8 steps, loss 0.08 to 0.0002) and distillation (LM Studio  
  `qwen2.5-1.5b-instruct` teacher to 8 answers to Quark-150M SFT, 8 steps).  
- SDXL LoRA fits 12 GB (60 steps, 5.78 GB peak); Qwen-Image-2.1 needs 20+ GB. `image_edit`  
  conditioning remains stub-tested (needs the ~20 GB edit weights).  
  
**Added / fixed**  
- `brewery calibrate [--json] [--path]`: calibration report (MAPE/MAE, over/under-predicted,  
  per-model factors) with the latest `brewery bench` line; `brewery estimate` applies median  
  measured/predicted memory and time factors automatically (`--no-calibration` opts out).  
  `telemetry.record_calibration` import bug fixed and predicted hours/tokens are now recorded.  
- `--compile` ROI hint in `brewery estimate` and `brewery train` past ~1,600 optimizer steps  
  (measured 0.70 to 0.50 s/step after ~327 s compile on Quark-150M, ~29% faster).  
- Windows tool discovery: `.exe` PATH variants plus LOCALAPPDATA/Programs, ProgramFiles and  
  ProgramFiles(x86) for llama.cpp; `nvidia-smi` fallback in System32 and NVIDIA's NVSMI folder;  
  `brewery doctor` hints where to install llama.cpp.  
- GRPO: accepts float `epochs` from `job.yaml` (previously `TypeError: float object cannot be  
  interpreted as an integer`), logs per-step loss/reward/advantage/kl to `metrics.jsonl` and  
  summarises `mean_reward`/`final_loss` in `results.json`.  
- Tests: `tests/test_compile_hint.py`, calibration factor/CLI/estimate tests, telemetry  
  calibration test, Windows discovery tests; slow RL tests pass with float epochs.  
  
## 0.3.0 — 2026-12-15

First release of the accelerated development line (based on upstream 0.2.1).

**Hardware acceleration**
- Low-precision training (`runtime.precision`: `fp8`, `mxfp8`, `nvfp4` through torchao), capability-gated per GPU with a bf16 fallback.
- Attention selection: FlashAttention 3/4 and FlexAttention when installed, SDPA otherwise (`--attn auto`); Liger fused kernels (`--liger`); sequence packing (`runtime.packing`, needs flash attention).
- Memory tuning: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, optional activation offloading, ScheduleFree / Lion in the optimizer guidelines.
- LoRA / QLoRA variants: PiSSA, OLoRA, EVA init, LoRA+ LR ratio, VeRA, NVFP4 weight quant on Blackwell.
- Multi-GPU `torchrun` launch with DDP or FSDP2 and interconnect-aware estimates; Apple Silicon MLX 4-bit QLoRA and GRPO; vLLM inference path (`BREWERY_VLLM=1`); YaRN long context; MoE router auxiliary loss.
- Objectives: SimPO, IPO, Dr. GRPO, DAPO.
- Telemetry and calibration: tokens/s, MFU, samples/s and peak VRAM in metrics; finished runs append to `calibration.jsonl`.
- GPU catalog refresh (RTX 5090 Laptop, B300, MI325X, H20; fp8/fp4 flags; refreshed prices), PyPI release workflow, `Dockerfile`, `docs/install.md`, `docs/hardware-capabilities.md`.

**Workflow**
- `brewery train --auto-batch` (auto batch-size probe, VRAM-budgeted and predictive), `metrics.jsonl` plus `brewery watch [--follow] [--notify]`, desktop notifications.
- `--best-checkpoint` / `--early-stop`, `brewery talk`, `brewery bench`, `brewery data stats|split|scrub`, `brewery eval report`, `brewery compare`, `brewery estimate` and cost tracking.
- Agent tools: `benchmark_hardware`, `compare_runs`, `dataset_lengths`, `estimate_cost`.

**Remote and wiring**
- Embedding training (`modality: embedding`) wired into the runner.
- Spot-instance resume: `brewery retry`, retry cap on the job record, local or SSH checkpoint detection, `retry_preempted` tool.
- RunPod rental provider: `brewery rent GPU --hours H --budget USD [--yes]`, `--list`, `--terminate ID`, `rent_gpu` / `terminate_rental` tools.
- MLX dispatch in the runner (`runtime.backend: mlx` / `brewery train --mlx`).
- Kaggle notebook target: `brewery notebook RUN_DIR --owner USER`, `submit_notebook` tool.
- GGUF preflight: llama.cpp auto-discovery (`$LLAMA_CPP`, common checkouts, PATH), install hints, `brewery doctor` line.

**Fixed**
- Autobatch: VRAM-budgeted predictive probe (no OOM-poisoned CUDA context on Windows), trainer batch-size sync, tokens/s reflects the fitted batch.
- Windows `os.replace` retries for status and project writes; project-state lock with a three-way merge; job identity via `BREWERY_JOB_ID` / `job_token`; corrupt credentials file rotation; `../` rejected in profile names; `init_from` cycles stopped; eval regex capped.

**Changed**
- README: feature-additions table, reworded Roadmap, new command rows. `docs/compute.md`, `docs/objectives.md`, `docs/install.md` and `docs/hardware-capabilities.md` updated.

## 0.2.1 — 2026-10-05

AMD GPUs on Windows and cross-platform paths, contributed by @tobitege (#1).

**Fixed**
- Hardware detection uses ROCm PyTorch to report AMD GPUs, VRAM and BF16 support on Windows without `rocm-smi`.
- When a GPU operation check fails or is incomplete, Brewery blocks local GPU training.
- File operations and SSH commands handle paths with spaces, Unicode and Windows backslashes.
- Project-relative paths and worker fingerprints use portable separators and consistent ordering.

**Changed**
- Local commands use the Windows system shell on Windows and Bash or `sh` on POSIX systems.

**Added**
- README: setup for training on your own NVIDIA or AMD GPU, with a constraints file that keeps AMD's PyTorch
  build on Windows.

**Also fixed**
- A fresh server without PyTorch is no longer reported as "GPU training not ready" before setup.
- The bf16 check works with PyTorch versions before 2.3.

## 0.2.0 — 2026-10-05 · Homebrew is now Brewery

The name clashed with the macOS package manager, so the project is now **Brewery**.

- Package `brewery-ai`, command `brewery`, module `brewery_ai`, repo `empero-org/brewery-ai` (old links redirect).
- Existing setups keep working: `~/.config/homebrew-ai` is moved to `~/.config/brewery-ai`, projects with a
  `homebrew.yaml` / `.homebrew/` are renamed on first open, `HOMEBREW_AI_*` environment variables are still read, an
  existing `~/.ssh/homebrew_ed25519` key is still used, and jobs started before the update are still recognised.
- Model cards now say "Brewed with Brewery" and carry the `brewery-ai` tag.
- Docs: `max_seq_len` in the model guidelines is shown as sized from your data (2048 is only the fallback).
- Uploads to an organisation now write the final repo id into the model card's usage code.

## 0.1.0 — 2026-10-05 · first public release (as Homebrew)

**The brewmaster**
- Guided agent REPL with four experience levels (Beginner, Hobbyist, Builder, Expert), a phase-based workflow
  (goal → compute → base model → data → recipe → training → taste test → bottling → sharing) and 41 tools.
- Guiding AI backends: Claude (Anthropic SDK; adaptive thinking, server-side fallbacks, refusal handling) and any
  OpenAI-compatible endpoint (OpenAI, OpenRouter, Ollama, LM Studio, vLLM, llama.cpp), with a text tool protocol for
  models without function calling. Capability tiers adapt tools and guidance to the model.
- Chat UI: framed input bar with a status footer (model · level · phase · tokens · context), shaded user turns, the
  model's thinking in a separate dim block (`/thinking on|full|off`), line editing and history, numbered menus in
  narrow or embedded terminals.

**Training**
- Text model families: Qwen3, Qwen3.5 (+ Qwen3.6/3.8 and Empero distills), Qwen3.5 MoE, Llama 3.1/3.2/3.3,
  Gemma 3, Gemma 4. Methods: LoRA, QLoRA, full fine-tuning.
- Objectives CPT, SFT and DPO, chainable into regimes (e.g. CPT → SFT → DPO); DPO without a second model in memory.
- Image LoRAs for Qwen-Image 2.1, with preview images rendered during training (a "before" set, then one per
  checkpoint) from the model in memory, a local one-page preview gallery (`/gallery`), and packaging of any kept
  checkpoint.
- Per-model hyperparameter guidelines; recipes are filled and sized to the GPU, with memory, time and cost estimates.
- Runs locally or on any SSH server (Runpod and Vast.ai guides): versioned worker sync, detached jobs, live status,
  clean stops (STOP file, works with torchrun and on Windows), rank-aware multi-GPU text training.

**Data**
- ETF (Empero Trace Format) v1: one `.jsonl` format for chats, system prompts, tools, reasoning, documents,
  preference pairs, raw text, completions and images; JSON Schema, validator and converters.
- Hugging Face search, inspection and import (text and images), local files, hand-written examples, `clean_dataset`.
- Opt-in synthetic data (create / transform / preference) in parallel batches with live progress, saved as each
  batch finishes; adjustable reasoning effort. AI captioning; preference collection from your model's own samples.

**Sharing**
- Model cards with training regime, data, licence notices, usage code and credits; licence compliance (Llama
  naming, Gemma terms, non-commercial notices); Hugging Face upload (private by default, never into an existing
  public repo by accident).

**Safety**
- Everything that costs money, installs software, sends data elsewhere or publishes asks for confirmation inside
  Brewery. SSH commands are parsed with an allow-list (no local command execution through ssh options); the HF
  token only goes to a server when a model needs it; secrets never pass through the chat.
