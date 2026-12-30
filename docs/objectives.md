# Training objectives

Every Brewery training job has an **objective**. The classic three are continued pretraining
(**cpt**), supervised fine-tuning (**sft**) and preference tuning (**dpo**) — see
[models.md](models.md) for their guardrails and [the README](../README.md#regimes-cpt--sft--dpo)
for chaining them into regimes. The preference and RL objectives below build on those.
All of them run through the same `propose_training_config` → `start_training` flow and stay
inside the model's hyperparameter guidelines.

| Objective | Data shape | Needs a reference model? | Use it when |
|---|---|---|---|
| `sft` | conversations (`messages`) | no | teaching behaviour, style, format, tools |
| `cpt` | raw text (`text`) | no | domain / language adaptation on a base model |
| `dpo` | preference pairs (`chosen`/`rejected`) | yes (computed once) | sharpening preferences with pairs in hand |
| `kto` | single labelled answers | yes (computed once) | you have good/bad answers, not pairs |
| `orpo` | preference pairs | **no** | SFT + preference in one reference-free stage |
| `rm` | preference pairs | no | training a reward model to score GRPO rollouts |
| `grpo` | prompts + a verifier | no | verifiable tasks (math, code, format) |

## KTO — Kahneman-Tversky Optimization

KTO needs **no pairs**: each completion carries a `label` (`true` desirable, `false` undesirable; `1` and
`0` work too). Records without a usable label are skipped. It
maximises the likelihood of desirable answers and suppresses undesirable ones against a reference
point, which makes it a good fit for feedback you collect as thumbs-up/down rather than as A/B
pairs. Like DPO it uses reference log-probabilities computed once from the stage's starting model.

## ORPO — Odds Ratio Preference Optimization

ORPO folds the SFT loss and a preference term into **one reference-free stage**: there is no
second model in memory. Its preference term is the published log-odds-ratio
(`-log σ(log-odds(chosen) - log-odds(rejected))`) over length-normalised sequence probabilities,
weighted by `alpha` against the chosen NLL. Use it when you have preference pairs but do not want
DPO's reference-model cost. The loss math is unit-tested and cross-checked against Hong et al.
2024 (`train/rl_losses.py::orpo_loss`).

## RM — reward models

An `rm` job puts a scalar value head on the model and trains it on preference pairs with the
Bradley-Terry ranking loss (`-log σ(r_chosen - r_rejected)`), reporting ranking accuracy. The
result is a **reward model** you can use to score GRPO rollouts when you have no programmatic
verifier. Its head (`value_head.pt`) is bundled into the export so the RM is a loadable artifact.

## GRPO — Group Relative Policy Optimization

GRPO is Brewery's verifier-driven RL objective. For each prompt it samples a group of completions,
scores them with a **verifier** (below), and updates toward the group-relative advantage with a KL
penalty and a hard sample cap — no value network, no reference model required. It runs as a custom
sample→verify→update loop (`train/grpo.py::grpo_train`), and a `review_rollouts` spot-check guards
against reward hacking by showing you the highest-reward answers to confirm.

### Verifiers

A GRPO (or RM) job declares a `verifier:` block in its YAML. Built-ins:

- `exact` — the completion equals a reference answer (numeric mode tolerates prose around a number).
- `format` — the completion matches a regex and/or parses as the expected JSON shape.
- `code` — the completion's program passes hidden input/output tests (fraction correct). It runs in
  a timeout-limited, environment-scrubbed subprocess with POSIX resource limits, a captured-output
  cap (`max_stdout_mb`) and an RSS watchdog (`max_memory_mb`, via psutil) — **not a security
  sandbox**; use a container/VM for untrusted code. `max_tests` caps how many tests are scored per
  completion and `strict_numbers` requires the output to *be* the number rather than merely contain it.
- `callable` — any `module.fn(prompt, completion) -> float` you bring (e.g. in a recipe). It is
  imported and called **in the training process**, so a recipe from someone else runs their code.
- `token_f1` — dense token-level F1 against a reference answer (partial credit for small models).
- `format_floor` — wraps another verifier and gives a small partial reward when a format regex matches.

GRPO jobs can also set `grpo.reward_preset` (`binary`, `token_f1`, or `format_floor`) to shape the
reward without changing the verifier. `brewery verifier audit --job job.yaml --cases cases.jsonl`
reports empty-response false positives, format sensitivity, reward variance, and labelled
accuracy/precision/recall by domain before you spend GPU time on a run.

```yaml
verifier: {type: exact, expected: "42", numeric: true}
```

## Distillation

Distillation trains a small **student** on a bigger **teacher**'s answers without hosting the
teacher. The `distill` tool has the teacher model answer a set of prompts (inline, or expanded from
an existing dataset), steerable with a `teacher_note`, and packages the answers as an SFT dataset
you then train on with `objective: sft`. It honours the synthetic-data consent and cost prompts,
since the teacher's outputs train another model.

## Embedding / classifier training

Embedding fine-tunes use a contrastive (InfoNCE / MultipleNegativesRanking) loss on ETF
`embedding` records — `(anchor, positive, negative)` triplets, with in-batch negatives by default.
Training is implemented in `train/embedding.py::run_embedding_training` (AutoModel backbone + peft
LoRA + InfoNCE, saving an adapter and a self-describing `embedding_config.json`), verified
end-to-end on a tiny CPU backbone and with real `Qwen/Qwen3-Embedding-0.6B` weights on GPU; the
loss and pooling are unit-tested (`train/rl_losses.py::contrastive_loss`, `pool_embeddings`).
Embedding jobs are wired into the runner: a job for an embedding model (`modality: embedding`,
`method: lora`, `objective: sft`; `full` and `qlora` are refused) is dispatched to
`train/embedding.py::run_embedding_job`, which reads the triplets from `data.train`, feeds each
optimizer step to `metrics.jsonl` / `status.json` (so `brewery watch` works) and writes the
adapter, `embedding_config.json` and `results.json` into the run folder.
Image-editing LoRAs use the ETF `image_edit` instruction-pair shape the same way.

## See also

- [compute.md](compute.md) — where to run these and how to ship the result.
- [eval.md](eval.md) — measuring whether a stage actually improved.
- [loop.md](loop.md) — the automated evaluate → fix → retrain cycle.
