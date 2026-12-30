<p align="center">
  <img src="assets/brewery-card.svg" alt="Brewery: brew your own AI model" width="840" />
</p>

<p align="center">
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-2.0.0-f2a541" alt="Version 2.0.0" /></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-f2a541" alt="Python 3.10 or newer" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-non--commercial%20research-f2a541" alt="Licence: Empero Research License 1.0, non-commercial research" /></a>
  <a href="https://github.com/empero-org/brewery-ai/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/empero-org/brewery-ai/ci.yml?branch=main&label=CI" alt="CI status" /></a>
  <img src="https://img.shields.io/badge/platforms-Linux%20%7C%20Windows%20%7C%20macOS-f2a541" alt="Linux, Windows and macOS" />
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#your-first-brew">Your first brew</a> ·
  <a href="#validation-status">What's tested</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="#licence">Licence</a>
</p>

<p align="center">
  <sub>Made by <a href="https://empero.org">Empero</a>, an independent AI research lab · <a href="https://github.com/empero-org">GitHub</a> · <a href="https://huggingface.co/empero-ai">Hugging Face</a></sub><br />
  <sub>Formerly Homebrew, renamed in 0.2.0 (no relation to the macOS package manager). Old links, projects and settings still work.</sub>
</p>

Brewery is a guided agent for fine-tuning language and image models. You chat with the *brewmaster*, an AI you choose
(Claude, any OpenAI-compatible model, or one on your own machine), and tell it what you want your model to do.

It finds a GPU, picks a base model that fits, helps you gather and clean the data, sets the hyperparameters, runs the
training, lets you taste the result, and can publish it to Hugging Face with a model card. You don't need to have trained
a model before. If you have, it takes over the busywork.

## Install

You need Python 3.10 or newer.

```bash
pip install "brewery-ai @ git+https://github.com/empero-org/brewery-ai.git"
```

That is all a laptop needs. Training happens on the machine with the GPU, which can be a server you rent.

<details>
<summary>Run it from a checkout</summary>

```bash
git clone https://github.com/empero-org/brewery-ai.git
cd brewery-ai
pip install -e ".[train]"
```

</details>

### Training on your own GPU

Install the training extras next to a PyTorch build for your hardware:

| Your machine | Setup |
|---|---|
| NVIDIA GPU, Linux | `pip install "brewery-ai[train] @ git+https://github.com/empero-org/brewery-ai.git"` (brings CUDA PyTorch) |
| NVIDIA GPU, Windows | Run `pip install torch --index-url https://download.pytorch.org/whl/cu128` first, then the same command. The default Windows build of PyTorch is CPU-only |
| AMD GPU (Linux or Windows) | Install the [ROCm build of PyTorch](https://pytorch.org/get-started/locally/) first (on Windows, [AMD's build](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/windows/install-pytorch.html)), then run the same command. On Windows, keep `PIP_CONSTRAINT=constraints-windows-rocm.txt` set so pip leaves AMD's PyTorch in place |
| Apple Silicon or CPU only | Tiny test runs only. The brewmaster helps you rent a GPU for real models |

`brewery hardware` shows what Brewery found. Before training locally it runs a real operation on the GPU, so a broken
driver shows up as a clear message instead of a crash mid-run. QLoRA and image LoRAs are only tested on NVIDIA GPUs so
far; on AMD, LoRA and full fine-tuning are the safe choice.

Docker, Windows notes and optional accelerators are in the [install guide](docs/install.md).

## Your first brew

```bash
brewery
```

The first run asks which AI should guide you and for its API key, which is stored only on your computer and readable
only by you. Then it asks your experience level and a project name, creates the project folder, and starts talking:

```text
● brewmaster
  Ahoy! I'm here to help you brew your own AI model. Tell me what you'd like it to do —
  chat in a certain style, know about a topic, use tools, draw in a style…

 › a chatbot that explains chemistry like a friendly pirate

● brewmaster
  ✻ thinking
    No GPU on this laptop; a 2-4B model with LoRA fits a rented 24 GB card…
  ⚙ checking hardware…
  Your laptop has no NVIDIA GPU, so we'll rent one for about an hour (~$0.40 on a 24 GB card)…
```

Close the terminal whenever you like. Training keeps running, and `brewery` in the project folder picks up where you
left off. If something seems off, `brewery doctor` checks your setup.

## How a brew works

| Phase | What happens |
|---|---|
| 🎯 Goal | The brewmaster asks what the model should do until it's concrete |
| 🖥️ Compute | Your GPU, or a rented server that Brewery prepares over SSH |
| 🧠 Base model | A model that fits the goal, the hardware and your licence needs; gated access is checked |
| 🌾 Ingredients | Find, import, write or generate data, and preview exactly what the model will learn |
| ⚙️ Recipe | Every hyperparameter comes from the model's guidelines and is sized to the GPU |
| 🔥 Brewing | Training runs detached, with live progress, loss curve and ETA; failures come with a plain-language fix |
| 👅 Taste test | Try prompts side by side with the base model; optionally collect preferences for DPO |
| 🍾 Bottling | Adapter or merged export, model card, licence files |
| 🚀 Sharing | Upload to Hugging Face (private by default), and a reminder to switch off rented servers |

You pick a level (🌱 Beginner, 🍺 Hobbyist, 🛠️ Builder or 🧪 Expert) and the explanations, questions and detail adapt.
Change it any time with `/level`.

> [!IMPORTANT]
> Anything that costs money, installs software, sends your data elsewhere or publishes something asks for your
> confirmation inside Brewery. The AI cannot skip these prompts. Passwords, API keys and tokens never go through the
> chat.

## Brewed with Brewery

Two demo models, each made start to finish in one guided session on a single rented GPU (an RTX PRO 5000 on Vast.ai)
with `xiaomi/mimo-v2.6-pro` on OpenRouter as the brewmaster. Brewery wrote the model cards too. The names date from
when the project was still called Homebrew.

| Model | What it is | How it was brewed |
|---|---|---|
| [**Homebrew-Qwen3.5-2B-Grandmas-Kitchen**](https://huggingface.co/empero-ai/Homebrew-Qwen3.5-2B-Grandmas-Kitchen) | Qwen3.5 2B that writes home-cooking recipes in a warm, chatty grandma voice | Public recipe dataset → cleaned → rewritten in the grandma voice with opt-in synthetic data → LoRA SFT (826 examples, ~2 epochs) |
| [**Homebrew-Qwen-Image-2.1-Y2K**](https://huggingface.co/empero-ai/Homebrew-Qwen-Image-2.1-Y2K) | Qwen-Image 2.1 LoRA for the early-2000s digicam snapshot look (trigger `y2kphoto`) | Hugging Face image dataset (160 captioned photos) + trigger word → LoRA with previews at every checkpoint → step 500 picked from the previews |

## What you can brew

| | Supported |
|---|---|
| **Text models** | Qwen3, Qwen3.5 (plus Qwen3.6/3.8 and Empero's Qwen3.8 / Qwythos models on the same architecture), Qwen3.5 MoE, Qwen4 MoE, Llama 3.1/3.2/3.3, Gemma 3, Gemma 4 and Empero's Quark 150M, with LoRA, QLoRA or full fine-tuning |
| **Image models** | LoRA adapters for Qwen-Image 2.1, Qwen-Image-Edit and SDXL: styles, characters, objects |
| **Embedding models** | Qwen3 Embedding, with LoRA |
| **Objectives** | Continued pretraining (CPT), supervised fine-tuning (SFT), preference tuning (DPO, KTO, ORPO), reward models, verifier-driven GRPO and distillation. See [objectives](docs/objectives.md) |
| **Data** | Hugging Face datasets (searched and previewed without downloading), local files, examples you write together, opt-in synthetic data, and preferences you pick from your own model's answers |
| **Where it trains** | Your own NVIDIA GPU or any SSH server, with step-by-step guides and price estimates for Runpod and Vast.ai. See [compute](docs/compute.md) |
| **What you get** | An adapter, merged model or GGUF file, with a model card and the base model's licence obligations handled (Llama naming, Gemma terms, non-commercial notices) |

Every supported model ships with hyperparameter guidelines per objective and method. The agent can only propose recipes
inside them, and memory, time and cost are estimated before anything runs. The numbers are in
[supported models](docs/models.md).

### Any other Hugging Face text model

Name a repo id that has no shipped profile and Brewery builds a conservative one from the Hub metadata, `AutoConfig` and
tokenizer: licence, size, context, chat format, common LoRA targets and default guidelines. The profile is embedded in
`job.yaml`, so the worker needs no network or profile file. Verified with `HuggingFaceTB/SmolLM2-360M-Instruct`.

The limits: text models only, the model must load with `transformers` and have a chat template, and gated models still
need a Hugging Face login. The guidelines are safe defaults, not hand-tuned. For tuned guardrails, write a profile:

```bash
brewery profiles template > my-model.yaml   # edit family, licence, chat format, LoRA targets, guidelines
brewery profiles add my-model.yaml
```

You can also drop the YAML into `~/.config/brewery-ai/profiles/`. `brewery models` lists the shipped profiles.

## Regimes: CPT → SFT → DPO

Each training job has one objective and can start from a previous stage (`init_from`). LoRA stages are merged into their
starting weights before the next one begins, so stages stack cleanly.

- **SFT** is the common case: an instruct model learns your behaviour, style, format or tools.
- **CPT → SFT** teaches a base model a domain or language from raw text, then how to chat.
- **SFT → DPO** sharpens preferences. Pairs can come from Hugging Face, from synthetic generation, or from your own
  model: Brewery samples two answers per prompt and you pick the better one in the terminal, or the guiding AI judges
  with a rubric and you spot-check its verdicts.

DPO computes its reference log-probabilities once, from the stage's starting model, so it never holds a second model in
memory. That goes for LoRA and full fine-tuning alike.

To keep improving a finished stage, the [brew loop](docs/loop.md) evaluates it, generates data for what it got wrong and
retrains, within caps you set.

## Making data

Most brews start from a Hugging Face dataset, your own files, or examples you write with the brewmaster. Everything is
stored as [ETF](docs/etf.md) (Empero Trace Format), one `.jsonl` layout for chats, tool calls, reasoning, RAG documents,
preference pairs, raw text and images.

Synthetic data is opt-in, and Brewery shows your provider's terms first. It can write new conversations from a brief,
rewrite an existing dataset ("answer like a cozy grandma"), or create preference pairs for DPO. Batches run in parallel
and are saved as they finish, so a cancelled run keeps its work. Reasoning models are asked not to think for simple
rewrites, which was several times faster in our tests. `clean_dataset` drops empty, duplicate or broken records and
keeps a backup.

## Watching an image LoRA learn

Qwen-Image LoRA runs render previews while they train: one set at step 0 from the base model, then one with every
checkpoint, always with the same seeds. Brewery downloads each set to `runs/<job>/samples/step_NNNNNN/` as you watch. Ask
the brewmaster for specific preview prompts (include the trigger word) or a different interval.

Every preview set has a saved checkpoint next to it. If step 500 looks better than the end, ask for that one to be
packaged instead.

For a side-by-side view, type `/gallery`. Brewery serves a page on your own computer
(`http://127.0.0.1:8765/<random token>/`, never reachable from outside) with checkpoints as rows and prompts as columns.
It refreshes while training runs. Click a picture to enlarge it, use ←/→ to walk through the checkpoints, and C to
compare with the base model.

## Renting a GPU

The guided flow never creates accounts or spends money for you. It recommends a GPU that fits, with approximate Runpod
and Vast.ai prices, creates an SSH key and walks you through renting. Paste the provider's SSH command and Brewery takes
over: hardware check, environment setup, data upload, training, results.

Brewery can also rent a RunPod pod from your own account. This prints the estimate and stops; add `--yes` to go ahead
and spend the money:

```bash
brewery rent rtx4090 --hours 4 --budget 5
```

> [!WARNING]
> The spending cap is only enforced while Brewery touches the project or `brewery rent --watch` is running. There is no
> background daemon, so if you switch your machine off with a pod running, it keeps billing. Stop it with
> `brewery rent --terminate ID`. Stopped pods and instances still bill for storage, so destroy them when you're done.

## Choosing the guiding AI

| Preset | Notes |
|---|---|
| Claude (Anthropic) | Best guidance. `claude-opus-5-5` by default; Sonnet 5.5 and Haiku 4.5 selectable |
| OpenAI | Any chat model with tool calling |
| OpenRouter | Many models behind one key |
| Ollama / LM Studio | Free and local. Use a 14B+ model with tool calling for good results |
| Custom | Any OpenAI-compatible server (vLLM, llama.cpp, …) |

Strong models get the full toolset. Small local models get step-by-step guidance and only the tools for the current
phase. Models without native tool calling are driven through a text protocol. Switch any time with `brewery setup`.

### Running the guide locally

With a local server, the conversation stays on your machine and you need no key or account. For llama.cpp and a GGUF you
already have:

```bash
llama-server -m ~/models/model.gguf --host 127.0.0.1 --port 8082 -c 8192
```

Run `brewery setup`, choose **Custom**, and enter:

- **Server URL**: `http://127.0.0.1:8082/v1`
- **API key**: none (answer no when it asks whether the server needs one)
- **Model name**: the path or name the server reports, e.g. `~/models/model.gguf`

If the server has a small context window (llama.cpp is often 8k), set it in `~/.config/brewery-ai/settings.yaml`.
Brewery then shortens the conversation before the server rejects a request:

```yaml
backend:
  context_budget_tokens: 8192
```

Two caveats. Without native tool calling Brewery falls back to a text protocol, which weaker models follow poorly. And a
local guide competes with your training run for the same GPU, unless it is small enough to share the card.

## Validation status

Brewery 2.0.0 was validated end to end on one machine: a single NVIDIA GB10 (DGX Spark, Linux aarch64, CUDA). Rows that
name the RTX 5070 Ti Laptop come from earlier versions. A 2-step run shows that a path works, not that the model learns.

### Run on real hardware

| Path | What was run |
|---|---|
| Text QLoRA | GB10: training, interruption and resume, vLLM eval, adapter and merged export, testing the exported model, checkpoint list/promote |
| SFT, CPT, DPO, KTO, ORPO, RM, GRPO, distillation | Tiny CPU smoke tests, plus GPU runs on the RTX 5070 Ti Laptop and GB10 (Qwen3-0.6B, Qwen3.5-0.8B, Gemma-4-E2B 2-step LoRA) |
| Image LoRA | GB10: training with previews, interruption, resume, checkpoint pruning. The Y2K demo model is a Qwen-Image LoRA |
| SDXL LoRA | 60 steps at 512px, 5.78 GB peak on the 12 GB RTX 5070 Ti Laptop |
| Qwen-Image-Edit LoRA | GB10: 2 steps at 512px in bf16, 39.67 GB peak, adapter and previews saved |
| Embedding LoRA | GB10: training, graceful stop, resume, checkpoint pruning (Qwen3-Embedding-0.6B) |
| GGUF export | Qwen3-0.6B to `Q4_K_M` and back, checked with `llama-server` |
| vLLM long context | Qwen3-8B at `max_model_len=40960`: 27,287-token prompt, 615,520-token KV cache, 15.03x maximum concurrency |
| Generic profile | SmolLM2-360M-Instruct: 2-step LoRA, loss 2.30, adapter saved, test and export verified |
| Qwen4 MoE (FP8) | GB10: 2-step LoRA on Qwen4-35B-A3B-FP8, loss 1.87, 37 MB adapter, 60.7 GB peak. Experts run in FP8, the rest in bf16. Needs `USE_HUB_KERNELS=YES` and a writable `TRITON_CACHE_DIR`. An earlier attempt with the bf16 checkpoint was killed for memory on the 121 GB machine (not reproduced) |
| Failure handling | OOM classification, disk guards, SSH end to end, malformed metered records, budget breaches, corrupt or partial checkpoints, interrupted export recovery, archive/path fuzzing, concurrent atomic writes |

On the GB10, 1,315 fast tests passed (4 skipped), along with 35 slow CPU tests and 4 GPU integration tests. Ruff and
mypy are clean.

### Not yet validated

| Path | Where it stands |
|---|---|
| Multi-GPU (FSDP, tensor parallel) | Unit-tested. Only one GPU was available |
| AMD ROCm | Not run on real hardware |
| Windows | 2.0.0 has not been run on it. 0.3.2 was, on a Windows 11 laptop with an RTX 5070 Ti |
| Apple MLX | Unit-tested. Needs an Apple Silicon Mac |
| Hugging Face upload, Runpod and Vast.ai rentals | Mocked tests and clean failure paths only for 2.0.0 |
| Kaggle notebooks | Unit-tested. Needs a live account |
| Colab notebooks | Scaffolding only. Google ships no official headless API |
| GitHub Actions | CI and release workflows checked locally (`actionlint`, release-gate tests), not yet run on GitHub |
| GRPO learning quality | GRPO runs and produces reward spread, but a longer run showed unstable loss/KL and no clear learning yet |
| Active data selection | Strong on the synthetic selection proxy, mixed in real training benchmarks |

## What's new in 2.0.0

Features that need hardware or packages missing on the validating machine (multi-GPU, MLX, flash-attn, Liger) are
unit-tested and fall back cleanly.

<details>
<summary><strong>Hardware and speed</strong>: low precision, attention kernels, multi-GPU, MLX, vLLM</summary>

| Feature | What it does | Use |
|---|---|---|
| Low-precision training | fp8 / mxfp8 / nvfp4 via torchao, gated per GPU, with a bf16 fallback | `runtime.precision` |
| Attention selection | FlashAttention 3/4 or FlexAttention when installed, otherwise SDPA with a warning | `brewery train --attn auto` (or `flex_attention`, `flash_attention_2/3/4`) |
| Liger fused kernels | Fused linear cross-entropy, RMSNorm, RoPE and SwiGLU; the chunked-CE trainer switches to fused CE | `brewery train --liger` |
| Sequence packing | Packs samples into one sequence with `cu_seqlens`; needs a flash-attention backend | `runtime.packing` |
| Memory tuning | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, optional activation offloading, ScheduleFree / Lion in the optimizer guidelines | `runtime.activation_offload` |
| LoRA / QLoRA variants | PiSSA / OLoRA / EVA init, LoRA+ LR ratio, VeRA, NVFP4 weight quant on Blackwell | `lora.init`, `lora.variant`, `lora.loraplus_lr_ratio`, `lora.quant` |
| Multi-GPU | `torchrun` launch with DDP or FSDP2, NVLink/PCIe detection, interconnect-aware estimates | `runtime.num_gpus`, `runtime.fsdp` |
| Apple Silicon | MLX 4-bit QLoRA and MLX GRPO on a Mac; MPS checks | `runtime.backend: mlx` or `brewery train --mlx` |
| vLLM inference | Optional backend for `brewery test` and `brewery eval run`: continuous batching, LoRA adapters, speculative decoding | `BREWERY_VLLM=1` |
| Long context | YaRN RoPE scaling and a context-parallel setting | `runtime.rope_scaling`, `runtime.context_parallel` |
| MoE | Router auxiliary loss and MoE-aware memory and time estimates | `runtime.moe_aux_loss` |
| GPU catalog | RTX 5090 Laptop, B300, MI325X, H20; fp8/fp4 flags on every card; refreshed rental prices | `brewery hardware`, `brewery estimate` |
| `torch.compile` hint | Suggests `--compile` past ~1,600 steps | `brewery train --compile` |

Measured on the RTX 5070 Ti Laptop (Quark-150M LoRA, 512 tokens, effective batch 16):

| Setting | Result |
|---|---|
| Default (bf16 + SDPA) | 0.70 s/step |
| `--compile` | 0.50 s/step after ~327 s of compile time, so it pays off past ~1,600 steps |
| `--auto-batch` | 0.70 s/step: no gain, at 2x the VRAM |
| FP8 | Runs, but no faster than bf16 on this GPU |

</details>

<details>
<summary><strong>Training and telemetry</strong>: new losses, embeddings, calibration, checkpoints</summary>

| Feature | What it does | Use |
|---|---|---|
| New losses | SimPO and IPO preference losses; Dr. GRPO and DAPO for GRPO | `runtime.preference_loss`, `runtime.grpo_loss` |
| Embedding training | LoRA on an embedding encoder, with metrics, status and watch | `modality: embedding` |
| Live metrics | tokens/s, MFU, samples/s and peak VRAM, one `metrics.jsonl` row per step | automatic |
| Calibration | Finished runs log predicted vs measured memory and time; estimates apply the median correction | `brewery calibrate [--json]` |
| Auto batch size | Predicts the largest micro batch that fits in VRAM without triggering an OOM, and keeps the effective batch with gradient accumulation | `brewery train --auto-batch` |
| Best checkpoint, early stopping | Loads the best eval-loss checkpoint at the end; stops after N evals without improvement | `brewery train --best-checkpoint --early-stop N` |

</details>

<details>
<summary><strong>Workflow</strong>: dashboard, chat, benchmarks, data tools, reports</summary>

| Feature | What it does | Use |
|---|---|---|
| Live dashboard | Progress bar, loss sparkline, throughput and ETA | `brewery watch RUN_DIR [--follow]` |
| Desktop notifications | Windows balloon tip, macOS osascript or Linux notify-send when a run ends | `brewery watch --notify` |
| `brewery talk` | Multi-turn chat with a tuned run (`/base`, `/clear`, `/system`, `/exit`) | `brewery talk RUN_DIR` |
| `brewery bench` | bf16 matmul TFLOPS and memory bandwidth against the catalog peak, appended to `benchmarks.jsonl` | `brewery bench [--size N]` |
| Data toolbox | Length percentiles and token budget, deterministic train/val split, PII scrubbing | `brewery data stats\|split\|scrub` |
| Eval report | Markdown report from `eval_summary.json` and the failed cases | `brewery eval report RUN_DIR` |
| Run comparison | Method, objective, loss, eval score, time, VRAM, tokens/s and cost side by side | `brewery compare RUN_A RUN_B` |
| Cost tracking | Memory, time and rental cost estimates, calibrated from your own runs; finished runs record `cost_usd` | `brewery estimate JOB.yaml [--gpu KEY] [--no-calibration]` |
| Agent tools | `benchmark_hardware`, `compare_runs`, `dataset_lengths`, `estimate_cost`, `retry_preempted`, `rent_gpu`, `terminate_rental`, `submit_notebook` | inside a session |

</details>

<details>
<summary><strong>Remote and distribution</strong>: spot resume, RunPod, Kaggle, GGUF, releases</summary>

| Feature | What it does | Use |
|---|---|---|
| Spot-instance resume | Relaunches crashed jobs from their latest checkpoint, locally or over SSH, up to a retry cap kept on the job record | `brewery retry [JOB] [--max-retries N]` |
| RunPod rental | Creates a pod with your SSH key, deletes anything over the hourly cap, and points the project at it | `brewery rent GPU --hours H --budget USD [--yes]` (`--list`, `--terminate ID`, `--watch`) |
| Kaggle notebooks | Submits a staged run as a notebook kernel, polls to completion and fetches the output | `brewery notebook RUN_DIR --owner USER [--fetch DIR]` |
| GGUF preflight | Finds llama.cpp (`--llama-cpp-dir`, `$LLAMA_CPP`, common checkouts, Windows program folders, PATH) or tells you how to install it | `brewery export RUN_DIR --gguf out.gguf` |
| Install and release | GitHub release workflow (tag `v*`), `Dockerfile` | [install guide](docs/install.md) |

</details>

<details>
<summary><strong>Reliability</strong>: Windows races, project locks, hardening</summary>

| Fix | What changed |
|---|---|
| Windows status race | `status.json` and project writes retry `os.replace` on `WinError 5` instead of killing a live run |
| Project state lock | `FileLock` plus a three-way merge, so two sessions on one project don't lose each other's updates |
| Job identity | A `BREWERY_JOB_ID` / `job_token` check, so a reused PID is not mistaken for a running job |
| Hardening | A corrupt `credentials.yaml` warns instead of crashing, invalid community profiles are skipped, `../` is rejected in profile names, `init_from` cycles are stopped, eval regexes run on at most 32k characters |
| Auto batch | VRAM-budgeted predictive probe, trainer batch size kept in sync, tokens/s reflects the fitted batch |

</details>

Still ahead: the Colab target and more image models. The [changelog](CHANGELOG.md) has the full history.

## Command line

`brewery` on its own starts or resumes the guided session, and that is all most brews need. The rest is there for
scripting and for looking under the hood.

<details>
<summary>All commands</summary>

**Setup and projects**

| Command | Purpose |
|---|---|
| `brewery` | Start or resume the guided session in the current project |
| `brewery new NAME` | New project |
| `brewery setup` | Choose or change the guiding AI |
| `brewery doctor [--fix]` | Check installation, guiding AI, Hugging Face login and hardware; `--fix` creates the config dir and clones/builds llama.cpp |
| `brewery hardware [--ssh "ssh …"]` | Hardware report of this computer or a server |
| `brewery bench [--size N]` | GPU benchmark: bf16 matmul TFLOPS and memory bandwidth |
| `brewery models [--modality text\|image\|embedding] [--all]` | Supported base models |
| `brewery profiles list\|search\|add\|validate\|template\|export` | Model profiles, shipped and your own |
| `brewery recipe export\|import\|list\|show\|try` | Shareable training setups |

**Jobs and runs**

| Command | Purpose |
|---|---|
| `brewery status [JOB]` | Training jobs of the current project |
| `brewery stop [JOB]` | Ask a running job to save a checkpoint and stop |
| `brewery retry [JOB] [--max-retries N]` | Resume a crashed or preempted job from its latest checkpoint |
| `brewery watch RUN_DIR [--follow] [--notify]` | Live dashboard: progress, loss curve, throughput, ETA |
| `brewery talk RUN_DIR` | Chat with a tuned run; `/base` toggles the base model |
| `brewery compare RUN_A RUN_B` | Side-by-side comparison of two runs |
| `brewery eval list\|show\|add\|run\|report` | Eval suites, runs and markdown reports |
| `brewery estimate JOB.yaml [--gpu KEY]` | Memory, time and rental cost of a job, using calibration data when present |
| `brewery calibrate [--json]` | How estimates compared with finished runs |

**Data**

| Command | Purpose |
|---|---|
| `brewery data stats\|split\|scrub` | Length stats, deterministic train/val split, PII scrubbing |
| `brewery etf validate\|stats\|convert\|schema` | Check, measure and convert ETF files |
| `brewery etf dedupe\|filter\|quality\|select` | Clean and curate ETF files |

**Remote**

| Command | Purpose |
|---|---|
| `brewery rent GPU --hours H --budget USD [--yes]` | Rent a RunPod GPU under a spending cap (`--list`, `--terminate ID`, `--watch`) |
| `brewery notebook RUN_DIR --owner USER` | Submit a staged run to Kaggle as a notebook kernel |

**Worker commands**, run on the training machine and used by Brewery itself: `brewery train JOB.yaml`,
`brewery chain JOB.yaml…`, `brewery test`, `brewery candidates`, `brewery export`, `brewery push`,
`brewery checkpoint list|promote`, `brewery verifier audit`. A successful push records a `published_in` reference in the
project's `publications.json` and the run's `publication.json`.

</details>

<details>
<summary>Inside a session</summary>

Commands: `/status`, `/jobs`, `/watch`, `/loop`, `/gallery`, `/level`, `/usage`, `/thinking`, `/help`, `/quit`.

The line under the input bar shows project, guiding model, level, phase, tokens and context. The brewmaster's thinking
appears as a dim, italic block above its reply; `/thinking full` shows all of it and `/thinking off` hides it.

| Variable | Effect |
|---|---|
| `BREWERY_AI_PLAIN_INPUT=1` | Plain `you ▸` prompt instead of the framed input bar, for very limited terminals |
| `BREWERY_AI_SIMPLE_PROMPTS=1` | Numbered choices instead of arrow-key menus (automatic in narrow terminals) |
| `BREWERY_AI_THINKING=on\|full\|off` | Initial thinking display |
| `BREWERY_AI_SYNTH_WORKERS=4` | Parallel requests for synthetic data (1–16) |

</details>

<details>
<summary>What's in a project folder</summary>

```text
my-pirate-bot/
  brewery.yaml         decisions and state (goal, model, compute, datasets, drafts, jobs, exports)
  data/                ETF datasets + manifests (source, licence, mapping)
  data/_sets/<name>/   training sets built from datasets (train.jsonl, eval.jsonl, images/)
  runs/<job_id>/       job.yaml, data copy, status.json, metrics.jsonl, train.log, final/ (adapter/model)
  .brewery/            conversation history (to resume)
```

Paths inside a project are relative, with forward slashes, so you can move or share the folder between computers and
systems. Your settings live in `~/.config/brewery-ai/` (`%APPDATA%\brewery-ai\` on Windows): `settings.yaml`,
`credentials.yaml` (readable only by you) and a `profiles/` folder for extra model profiles.

</details>

## Documentation

| Guide | What is in it |
|---|---|
| [Install](docs/install.md) | pip, checkout, Docker, GPU and Windows notes |
| [Compute](docs/compute.md) | Your GPU, SSH, rentals, Kaggle, Apple Silicon, and shipping the result |
| [Supported models](docs/models.md) | Every model with its hyperparameter guidelines (generated) |
| [Objectives](docs/objectives.md) | SFT, CPT, DPO, KTO, ORPO, reward models, GRPO, distillation, embeddings |
| [ETF](docs/etf.md) | The Empero Trace Format |
| [Eval](docs/eval.md) | Eval suites, the AI judge and regression gating |
| [Brew loop](docs/loop.md) | Evaluate, fix and retrain automatically |
| [Hardware capabilities](docs/hardware-capabilities.md) | What newer GPUs offer and how Brewery uses it |
| [Sharing](docs/sharing.md) | Recipes, community profiles, data converters, tutorials |
| [Privacy](docs/privacy.md) | What is stored locally, what leaves your machine, how to opt out |
| [Architecture](docs/architecture.md) | How the pieces fit together |

## Development

```bash
uv venv && uv pip install -e ".[dev]"
pytest -m "not slow"   # fast suite
pytest -m slow         # tiny CPU training runs: SFT/full/CPT→SFT→DPO, export, a detached local job
```

[CONTRIBUTING.md](CONTRIBUTING.md) has the full check list. Something broke, or an idea? Open an
[issue](https://github.com/empero-org/brewery-ai/issues). For a vulnerability, please follow [SECURITY.md](SECURITY.md)
instead of posting it publicly.

## Licence

Brewery is released under the **Empero Research License v1.0**: it is free for non-commercial research use —
academic research, scientific evaluation, benchmarking, education, and personal experimentation. Any commercial
use (revenue-generating products or services, hosted APIs, internal production workflows of for-profit organisations,
or commercial training/distillation with the tool or its outputs) needs a separate written commercial licence from
Empero (hello@empero.org). Models you brew inherit these terms, and remain subject to the licences of the base
models and datasets you used. See [LICENSE](LICENSE).
