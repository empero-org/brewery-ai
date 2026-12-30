# Where to train, and how to ship it

Training happens on whatever machine has the GPU. Your laptop only runs the light control plane and
talks to the GPU box over SSH: Brewery prepares the server, uploads data, runs jobs detached and
follows progress live. This page covers each option, and how to ship the result.

## Your own machine

| Hardware | Setup | Notes |
|---|---|---|
| NVIDIA GPU (Linux/Windows) | `pip install "brewery-ai[train] …"`; on Windows, [CUDA PyTorch first](install.md#gpu-notes) | the tested path for LoRA, QLoRA and image LoRAs |
| AMD GPU (ROCm) | install ROCm PyTorch first, then the same command | LoRA and full fine-tuning are the safe choice; QLoRA/image are NVIDIA-only so far |
| Apple Silicon (MPS) | control plane + tiny test runs | see below |
| CPU only | control plane | real training needs a GPU or a rental |

`brewery hardware` reports what Brewery found. Before it trains locally it runs a real GPU
operation, so a broken driver shows up as a clear message instead of a crash mid-run.

### Apple Silicon

On a Mac the RAM is **unified** (CPU + GPU + OS share one pool), so the estimator's GPU fit check
has a unified-memory variant (`MemoryEstimate.fits_unified`, with a more conservative headroom).
Treat MPS as a **tiny-test-run** path — a ~2B model with LoRA at short sequences at most; real
training belongs on a CUDA GPU or a rental.

### MLX (experimental)

For Apple Silicon there is an experimental **MLX** LoRA backend (`train/mlx.py`) that fine-tunes
≤8B models through `mlx-lm` against unified memory. It is import-guarded (the module loads
anywhere; the training run needs `mlx`/`mlx_lm` on a Mac) and experimental — the PyTorch/CUDA path
remains the supported one. Jobs reach it through the runner: `runtime.backend: mlx` (or
`brewery train job.yaml --mlx`) asks for MLX explicitly, and `backend: auto` picks it on an Apple
Silicon Mac with `mlx` installed for LoRA `sft`/`grpo` jobs of at most 8B parameters.

## A rented server (SSH)

The guided SSH flow never creates accounts or spends money for you. It recommends a GPU that fits
(with approximate Runpod / Vast.ai prices), creates an SSH key, and walks you through renting. Paste
the provider's SSH command and Brewery takes over: hardware check, environment setup, data upload,
training, results. Stopped pods still bill for storage, so destroy them when you're done.
Automatic rental below does provision a paid pod from your own account.

### Automatic rental (opt-in)

Brewery can rent a RunPod GPU from your account, use it as a normal SSH target **under a spending
cap**, and tear it down when you're finished. It is opt-in, and the agent asks before any spend. Set
`RUNPOD_API_KEY`, then:

| Command | What it does |
|---|---|
| `brewery rent rtx4090 --hours 4 --budget 5 --yes` | Creates a pod, records it in the project and points the project's compute at it. A pod priced above the cap is refused and deleted again |
| `brewery rent --list` | Lists the project's rentals |
| `brewery rent --terminate ID` | Stops one |
| `brewery rent --watch` | Enforces the cap in the foreground until no rental is running (Ctrl+C to stop) |

> [!WARNING]
> There is no background daemon. The cap is wall-clock: the rental record stores `started_at` and
> `budget_usd`, and Brewery terminates the pod once `elapsed hours x hourly cost` reaches the cap. It
> checks this whenever it touches the project (a job status poll, `brewery rent --list`, or before
> renting again) and while `--watch` runs. If you switch your machine off with a pod running, nothing
> stops it until Brewery runs again.

The agent tools are `rent_gpu` and `terminate_rental`; the code is in `remote/rental.py` and
`remote/runpod.py`. The request shapes, budget guard and teardown are unit-tested with a fake
transport. A real rental has not been verified and needs a RunPod account with credit.

### Spot / preemptible instances

Spot boxes get reclaimed. Brewery's runner saves checkpoints (on `save_steps` and on SIGTERM), and
`JobManager.resume_preempted` relaunches a crashed job from its latest checkpoint, up to a retry cap
that is kept on the job record — so a reclaimed spot instance resumes instead of starting over.
`brewery retry [JOB]` (or the agent `retry_preempted` tool) resumes every crashed job that has a
checkpoint; `brewery status` prints a hint when one is waiting. Checkpoints are looked for locally or on
the job's SSH server, and only complete ones (with `trainer_state.json`) count. The retry guard and loop
are unit-tested, not yet exercised by a real preemption.

## Free-tier notebooks: Kaggle (wired) and Colab (scaffolding)

`brewery notebook RUN_DIR --owner USER` submits a staged run (`job.yaml` + `data/`) to Kaggle as a
kernel and polls it to the end; `--fetch DIR` downloads the output. The agent's `submit_notebook` tool
does the same. A 7–8B QLoRA SFT fits a free T4. Small text files travel beside the notebook; attach
real datasets as a Kaggle dataset.

- **Kaggle** uses the official `kaggle` CLI (`kernels push` / `status` / `output`). You need
  `pip install kaggle` and credentials (`~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY`).
  Metadata, status mapping and commands are unit-tested; an end-to-end run has not been verified.
  Kaggle has no API to cancel a running kernel, so `terminate` does nothing there.
- **Colab** is scaffolding. Google ships no official headless API to execute a notebook (browser
  automation is fragile, and Colab Enterprise is a separate paid product), so submitting raises a
  "wire the SDK" error until there is a sanctioned way.

Both are job-submission platforms rather than SSH servers, so they have their own integration in
`remote/notebook.py`: a `NotebookPlatform` protocol, the `run_notebook_job` orchestrator (submit → poll →
terminate on timeout → fetch) and the `build_training_notebook` payload.

## Multi-GPU: FSDP

For large **full** fine-tunes that exceed one GPU, set `runtime.fsdp` (e.g. `full_shard` or
`full_shard auto_wrap`) on the job. It requires ≥2 GPUs (validated) and rides the existing
torchrun launch path to shard the model. The config + guard are unit-tested; the distributed run
needs multi-GPU hardware.

## Shipping the result

- **Hugging Face** — export an adapter or a merged model, generate a model card (training regime,
  data, licences, credits), apply licence compliance (Llama naming, Gemma terms, non-commercial
  notices) and upload (private by default). See [the README](../README.md).
- **GGUF (llama.cpp / Ollama)** — `train/export.py::export_gguf` merges any adapter into the base,
  runs llama.cpp's `convert_hf_to_gguf.py`, then `llama-quantize` to a chosen level
  (`Q4_K_M`, `Q8_0`, `F16`, …) and smoke-tests the file. Brewery looks for llama.cpp in
  `--llama-cpp-dir`, `$LLAMA_CPP`, `~/llama.cpp` (and a few common checkout paths) or on PATH, and
  `brewery doctor` reports whether it was found. The guards and tooling discovery are unit-tested, and
  the conversion round-trip is verified on a real run: Qwen/Qwen3-0.6B LoRA SFT to Q4_K_M
  (0.37 GB, 310 tensors), loaded and generating in llama-cli. GGUF conversion needs a standard
  llama.cpp architecture: QuarkForCausalLM (the Quark family's remote-code arch) is not one, so
  Quark models cannot be converted to GGUF - export a standard Qwen3/Llama/Gemma checkpoint instead.
- **Reward models** — an `rm` export bundles its `value_head.pt` alongside the adapter so the RM is
  a loadable artifact, not just weights.

## See also

- [objectives.md](objectives.md) — what you can train.
- [sharing.md](sharing.md) — recipes, profiles and data on-ramps.
