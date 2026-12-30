# Installing Brewery

Brewery installs in two parts: the light **control plane** (the guided agent, on your laptop, no GPU needed) and the
**training stack** (PyTorch, transformers, PEFT, bitsandbytes), installed on the machine that trains: your GPU box, a
rented server, or a Mac.

## Requirements

- Python 3.10 or newer (CI runs the fast suite on 3.11 and a compatibility
  subset on 3.10 and 3.12).
- For training: an NVIDIA GPU with CUDA 12.8+ (Ada, Hopper or Blackwell), an AMD GPU with ROCm, or
  Apple Silicon (the experimental MLX backend).
- Optional accelerators: `torchao` (fp8 / mxfp8 / nvfp4 precision), `liger-kernel` (fused kernels),
  `flash-attn` (FlashAttention 2; 3 for Hopper, 4 for Blackwell), `vllm` (fast test and eval),
  `schedulefree` and `bitsandbytes` (8-bit optimizers, QLoRA). All are optional and detected at
  run time.

## From GitHub

Brewery is distributed from GitHub, not PyPI. Install a released wheel directly:

```bash
pip install https://github.com/empero-org/brewery-ai/releases/download/v2.0.0/brewery_ai-2.0.0-py3-none-any.whl
```

Or install the current `main` branch:

```bash
pip install "brewery-ai @ git+https://github.com/empero-org/brewery-ai.git"
```

For training on the machine with the GPU:

```bash
pip install "brewery-ai[train] @ git+https://github.com/empero-org/brewery-ai.git"
```

## From a checkout

To run the current `main` branch:

```bash
git clone https://github.com/empero-org/brewery-ai.git
cd brewery-ai
pip install -e ".[train]"
```

## Guiding the brew with a local model (no API key)

The guiding AI can run on your own machine, so Brewery needs no account and no key:

```bash
llama-server -m ~/models/model.gguf --host 127.0.0.1 --port 8082 -c 8192
brewery setup   # choose "Custom", enter http://127.0.0.1:8082/v1, leave the key empty
```

Ollama (`http://localhost:11434/v1`) and LM Studio (`http://localhost:1234/v1`) have their own presets. The settings
live in `~/.config/brewery-ai/settings.yaml` (`%APPDATA%\brewery-ai\settings.yaml` on Windows) and can be edited by
hand. The README has the [caveats about tool calling](../README.md#running-the-guide-locally).

A local server usually has a much smaller context window than a hosted one (llama.cpp defaults to 8k, and the guided
session's system prompt alone is several thousand tokens). Tell Brewery the window so it can keep the conversation
inside it instead of being rejected:

```yaml
backend:
  context_budget_tokens: 8192
```

When the window is exceeded, Brewery summarises the conversation and continues.

## GPU notes

| GPU | What to do |
|---|---|
| NVIDIA, Linux | Nothing extra: `pip install ".[train]"` pulls a CUDA build of PyTorch. That build targets CUDA 13; if your driver only supports 12.8, run `pip install torch --index-url https://download.pytorch.org/whl/cu128` first |
| NVIDIA, Windows | Run `pip install torch --index-url https://download.pytorch.org/whl/cu128` first, then `pip install ".[train]"`. PyPI's Windows build of PyTorch is CPU-only |
| NVIDIA, fp8/fp4 training | `pip install torchao` (fp8 on sm89+, mxfp8/nvfp4 on Blackwell) |
| NVIDIA, FlashAttention | `pip install flash-attn` (Hopper: flash-attn 3 / `flash_attn_interface`; Blackwell: flash-attn 4) |
| NVIDIA, fused kernels | `pip install liger-kernel` (or pass `--liger`) |
| AMD (ROCm) | Install the ROCm build of PyTorch first, then `pip install ".[train]"`; QLoRA needs a multi-backend bitsandbytes |
| Apple Silicon | `pip install mlx mlx-lm` for the experimental MLX backend (4-bit LoRA, GRPO) |

## Windows notes

- Brewery looks for external tools on PATH (including the `.exe` variant) and in the usual install folders:
  - `llama.cpp` in `%LOCALAPPDATA%\Programs\llama.cpp`, `%ProgramFiles%\llama.cpp`,
    `%ProgramFiles(x86)%\llama.cpp`, `C:\llama.cpp` and `%USERPROFILE%\llama.cpp`. `brewery doctor` prints where to
    install it when it is missing.
  - `nvidia-smi` in `C:\Windows\System32` and `C:\Program Files\NVIDIA Corporation\NVSMI`.
- Calibration data lives in `%APPDATA%\brewery-ai\calibration.jsonl` (`~/.config/brewery-ai/` on Linux and macOS).
  `brewery calibrate` shows the predicted-vs-measured report, and `brewery estimate` applies the
  median factors automatically (use `--no-calibration` for the raw estimate).
- `brewery estimate` and `brewery train` print a `--compile` hint once a job has at least ~1,600
  optimizer steps (measured 0.70 to 0.50 s/step after ~327 s compile on Quark-150M).

## Docker

```bash
docker build -t brewery .
docker run --gpus all -v "$PWD:/workspace" brewery train job.yaml
```

The image is based on `nvidia/cuda:12.8.1-runtime-ubuntu24.04` and installs the `train` extra.

## Verify the install

```bash
brewery doctor          # environment, packages, GPU, guiding AI
brewery doctor --fix    # also create the config dir and clone/build llama.cpp when missing
brewery hardware        # what the GPU can do (bf16, fp8, flash-attention, ...)
```

## Releasing (maintainers)

Push a `v*` tag matching the version in `src/brewery_ai/__init__.py` and the dated
`## <version>` heading in `CHANGELOG.md`. `.github/workflows/release.yml` first calls the
complete CI workflow as a reusable quality gate (fast and slow tests, lint, typecheck,
dependency audit, and secret scan). The build job verifies the tag and changelog, builds the
sdist and wheel, runs `twine check`, installs the wheel in a clean venv and smoke-tests
`brewery --version`. It then creates a GitHub release with the wheel and sdist attached, and
publishes the same files to PyPI. A manual `workflow_dispatch` runs the build and checks
without releasing.

PyPI uses trusted publishing, so no API token is stored anywhere. It needs a one-time setup by
the owner of the PyPI account: under Publishing on pypi.org, add a GitHub publisher with owner
`empero-org`, repository `brewery-ai`, workflow `release.yml` and environment `pypi`. Without it
the PyPI job fails and the GitHub release is still created. PyPI never accepts the same version
twice.
