# Privacy and local data

Brewery is local-first: the control plane runs on your computer, and nothing is
uploaded unless you ask for it (or a feature you invoke needs a remote call).

## What is stored locally

| Location | Contents |
|---|---|
| `~/.config/brewery-ai/` (or `$BREWERY_AI_HOME`) | settings, the guiding-AI API key, the Hugging Face token (readable only by you), and `calibration.jsonl` |
| `~/.config/brewery-ai/calibration.jsonl` | predicted-vs-measured samples from finished runs: model id, objective, method, GPU key, memory/time prediction and measurement, token count. No prompts, no dataset contents. |
| your project folder | `brewery.yaml` (decisions, job records, rental records), `data/` (ETF datasets and manifests), `runs/` (logs, metrics, checkpoints, eval results) |

## What leaves your machine

- **Guiding AI**: the conversation and the tool results you approve are sent to the
  backend you configured (Claude, OpenAI, OpenRouter, a local Ollama/LM Studio server,
  or any OpenAI-compatible endpoint).
- **Synthetic data / judging**: the prompts and seed rows you ask it to process go to
  the configured guiding AI or judge backend.
- **Hugging Face**: model/dataset downloads and uploads use the Hub; the token is only
  sent to a remote worker when a job needs it.
- **Remote training**: the job file, data and code are sent to the SSH/rental/notebook
  worker you chose.
- **Rented compute**: RunPod API calls carry your `RUNPOD_API_KEY`; the pod bills until
  it is terminated (the spending cap is enforced by Brewery, see `docs/compute.md`).

Brewery itself does not phone home: there is no analytics endpoint and no automatic
upload of `calibration.jsonl`.

## Opting out / cleaning up

- Delete `~/.config/brewery-ai/calibration.jsonl` to remove calibration history; pass
  `--no-calibration` to `brewery estimate` to ignore it for one run.
- Set `BREWERY_AI_HOME` to keep all Brewery config in a different directory.
- Set `HF_HUB_DISABLE_TELEMETRY=1` to silence `huggingface_hub`'s own telemetry.
- Use a local guiding AI (Ollama / LM Studio) if you want the conversation to stay on
  your machine.
- Secrets are redacted from error output and never passed through the chat; see
  [SECURITY.md](../SECURITY.md).
