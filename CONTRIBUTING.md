# Contributing to Brewery

Thanks for helping! Brewery is a Python package (`src/brewery_ai`) with a
control plane that runs on a laptop and a training worker that runs where the
GPU is.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install "torch>=2.4" --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

For the tiny CPU-training tests also install the training extras:
`pip install -e ".[dev,train]"`.

## Checks before a PR

```bash
pytest -m "not slow and not network"   # fast suite (no GPU, no network)
pytest -m "slow and not gpu"           # tiny CPU training runs
pytest -m gpu                          # real CUDA/ROCm integration tests
ruff check src tests
python -m mypy
```

`pytest -m gpu` covers QLoRA train/eval, embedding `init_from`, image LoRA resume, and (when
vLLM is installed) vLLM eval. It skips cleanly on a machine without a GPU, so the CPU CI slow job
runs `-m "slow and not gpu"`.

CI runs the same commands, plus branch coverage with the 65% gate, Python 3.10/3.12 compatibility
subset, Windows offline subset, a dependency audit and a secret scan. Tag releases call this complete
workflow as a reusable quality gate before building or publishing. Actions are pinned to commit SHAs;
Dependabot keeps them current. CI tooling (ruff, build, pip-audit and their transitive dependencies)
is installed from the hash-locked `requirements/ci-tools.txt`; regenerate it with:

```bash
uv pip compile requirements/ci-tools.in --generate-hashes --python-version 3.11 --no-header -o requirements/ci-tools.txt
```

## Guidelines

- Keep the control-plane / worker split: the laptop must not need torch.
- New behaviour needs a test; pure functions (losses, ETF converters, config
  validation) are the easiest to cover.
- Keep docs in sync: `README.md` and `docs/`.
- Never commit secrets or real API keys; tests must run offline.
- Use clear, imperative commit messages (e.g. `fix: ...`, `docs: ...`).

## Reporting security issues

See [SECURITY.md](SECURITY.md) — please report privately, not in a public issue.
