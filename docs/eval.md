# Measuring a stage: eval suites, the judge, and gating

Brewery's eval layer turns "is this model any good?" into a check you can run automatically and gate a
training run on. The [brew loop](loop.md) uses the same result to decide whether to keep improving.

## Eval suites

An **eval suite** is a named, reusable bundle of prompts and the answers you expect from them.
You build one with `save_eval_suite` (or `brewery eval add`), list them with `list_eval_suites`
(`brewery eval list`), and run one against a stage with `run_eval`
(`brewery eval run RUN_DIR --suite FILE`). Suites
are plain files under the project, so they travel with a [recipe](sharing.md) and can be shared.

Write a suite when you can answer "what does a good response look like?" — that's the bar for
gating on it. If you can't express the goal, the loop has nothing to optimise against (see
[loop.md](loop.md#when-to-loop-and-when-not-to)).

## Deterministic metrics

`run_eval` scores every completion with a pack of metrics that need no model or API:

- **format adherence** — does the answer match the structure you asked for (JSON shape, tags, …)?
- **length drift** — has it collapsed to one-liners or run away into rambling?
- **repetition** — is it stuck in loops (the classic small-LoRA failure)?
- **stop tokens** — did it bleed a stop sequence into the output?
- **perplexity** — a reference-model likelihood sanity check on the answers.

They are cheap, reproducible and run on the worker, so gate on these first.

## AI-judged rubrics

For qualities a regex can't capture (helpfulness, tone, correctness of reasoning), `judge_eval`
scores completions against a **rubric** with your guiding AI — the same rubric machinery the DPO
preference judge uses, so one judge backs both "pick the better answer" and "grade this answer."
Judged scores are advisory: spot-check them, since a judge can be gamed the same way a verifier can.

## Regression gating

A stage **passes its gate** only if its eval score holds against a baseline — `apply_gate` /
`gate_passed(run_dir)` return a boolean plus reasons, and `brewery eval run` exits `0` on a pass,
`2` on a gate failure, `1` on an error. That boolean is exactly what the brew loop reads to decide
whether an iteration improved the model or whether to stop and try different fix-up data.

## See also

- [loop.md](loop.md) — the automated evaluate → classify failures → generate data → retrain cycle.
- [objectives.md](objectives.md) — the objectives these measurements judge.
