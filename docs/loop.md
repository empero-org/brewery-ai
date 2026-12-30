# The brew loop

The brew loop is Brewery's "improve it until it's good" cycle: evaluate a finished
stage, and while it falls short, work out *why*, generate data that attacks exactly
those weaknesses, and chain a new training stage from it — repeatedly, within hard
caps, until the model passes or you say stop.

It is built from the pieces you already use (`run_eval`, `classify_failures`,
`generate_fixup_data`, `propose_training_config`, `start_training`, `watch_training`)
and a small state machine in `brewery_ai/loop.py` that keeps the guardrails and the
resume point. The agent drives it with `run_brew_loop` (or `propose_next_stage` for a
single, plan-only step), and you watch it with `/loop`.

## When to loop (and when not to)

Loop when you have:

- **a concrete goal you can measure.** The loop is only as good as its eval suite. If
  you cannot write down "a good answer looks like this", you cannot gate on it.
- **a finished base stage.** The loop refines a model that already works roughly; it
  is not a substitute for getting the first SFT/CPT stage right.
- **headroom in the caps.** Every iteration costs GPU-hours and (for fix-up data) API
  credit. Set `max_iterations` / `max_gpu_hours` / `max_synthetic` to what you are
  willing to spend.

Do **not** loop when:

- The deterministic gate already passes and a spot-check of the samples looks right —
  more iterations would be spend without signal.
- The failures are conceptual (wrong base model, wrong data domain, a goal you cannot
  yet express). Fix the ingredients first; a loop cannot invent data you have no idea
  how to judge.
- You are on a metered rental and cannot afford a surprise. The loop confirms each
  iteration, but training still bills until you stop the server.

## The cycle

Each iteration does five things:

1. **Evaluate** the current stage against your eval suite (`run_eval`). This writes
   `eval.jsonl` (every answer + its checks) and `eval_summary.json` (the aggregate and
   the `gate` boolean).
2. **Gate.** If `pass_rate` holds against the threshold and the previous stage (the
   regression baseline), the gate passes and the loop stops — the model is done.
3. **Classify** the failures (`classify_failures`) into fixed categories: `format`,
   `instruction`, `truncation`, `repetition`, `length_drift`, `quality`, `other`.
4. **Generate targeted fix-up data** (`generate_fixup_data`): for each category, a
   brief that attacks exactly that weakness, producing ETF examples registered as a
   dataset with a manifest linking them back to the eval run.
5. **Chain a new stage** (`propose_training_config` → `start_training` →
   `watch_training`): an SFT stage on the fix-up data, starting from the current
   weights (`init_from`), sized to your GPU with memory/time/cost estimated up front.

Then it repeats from step 1 on the new stage.

## Guardrails and cost

`loop.py::should_continue` stops the loop when any of these is true, and the status is
recorded so you can see why:

- `max_iterations` — how many fix-up iterations to allow (default 3).
- `max_gpu_hours` — total training hours spent (default 6.0). The next stage's
  estimate is checked *before* it starts, so a stage that would blow the budget is
  never launched.
- `max_synthetic` — total fix-up examples generated (default 200).
- a **declined iteration** — `run_brew_loop` asks you to confirm each fix-up pass;
  saying no stops the loop cleanly (`status: declined`).

Cost comes from two places: GPU time (training + eval generation) on your machine or
rental, and API credit for the fix-up data (written by your guiding AI) and any
`judge_eval` rubric scoring. `propose_training_config` estimates the GPU time/cost for
the proposed stage before anything runs, exactly as it does for a normal recipe.

State is saved to `.brewery/loop_state.json` after every step, so a loop survives the
REPL closing and can be **resumed** — `run_brew_loop` with the same `job_id` picks up
where it left off (between iterations, never mid-training).

## Writing an eval suite

An eval suite is a YAML (or JSON) file — stored in the project under `eval_suites/`
via `save_eval_suite` / `brewery eval add`, so it is reusable and shareable. Each item
is a prompt (or a full message list) with optional checks and an optional reference
answer:

```yaml
name: grandma-kitchen
defaults:
  max_new_tokens: 256
items:
  - prompt: "How do I make pancake batter?"
    expect:
      contains: "flour"        # a substring that must appear
      max_words: 200           # word bounds
    reference: "Sift the flour, whisk in the eggs and milk, and rest the batter."
  - prompt: "Reply with the batch number as JSON."
    expect:
      format: json             # the completion must parse as JSON
      regex: '"batch"\\s*:'    # and contain this pattern
  - prompt: "What should I never do when frying a turkey?"
    expect:
      min_words: 20            # enough to be substantive
```

The `expect` checks are the **deterministic gate**: `format: json`, `contains`,
`regex`, `min_words`, `max_words`, and `allow_truncated` (default false — a completion
that hits `max_new_tokens` fails the item). A reference answer adds **perplexity** to
the report. Keep the suite small and sharp (10–40 items) covering the cases that
matter, including a few edge cases where the right behaviour is to clarify or decline.

For what the checks *cannot* see — tone, helpfulness, safety — add an AI rubric pass
with `judge_eval`: it grades every answer 1–5 against a rubric (your project goal, or
one you write), caches the verdicts, and folds an `ai_judge` section and a combined
gate into `eval_summary.json`. Use `spot_check` to review a sample of the AI's verdicts.

## Running it

From the REPL, the brewmaster can:

- `run_eval` a finished stage (deterministic gate), optionally `judge_eval` it
  (rubric), and `classify_failures` to see the categories.
- `propose_next_stage` for a **plan-only** proposal (what the next stage would be and
  why, with the estimate) before you commit.
- `run_brew_loop` to run the whole capped, resumable cycle.

On the command line (worker side), the same evaluation is `brewery eval run`:

```bash
brewery eval run runs/<job> --suite eval_suite.json --out eval.jsonl --summary eval_summary.json
brewery eval run runs/<job> --suite eval_suite.json --baseline runs/<prev>/eval_summary.json --threshold 0.8
```

`/loop` shows the dashboard: status, iteration, spend vs caps, and a per-iteration
table (job, gate, pass_rate, the data/time delta each fix-up added, and the categories
it attacked).

## Where it lives

- `brewery_ai/loop.py` — `LoopState`, the caps (`should_continue`), `record_iteration`,
  the injectable `LoopSteps` and the pure `run_loop` orchestrator, `plan_next_stage`,
  and `loop_dashboard`. Unit-tested without a GPU (`tests/test_loop.py`).
- `brewery_ai/train/eval.py` — the eval harness, the metric pack, `cluster_failures`
  and the `gate_passed` contract the loop reads.
- `brewery_ai/agent/tools/training.py` — `run_eval`, `judge_eval`, `classify_failures`,
  `generate_fixup_data`, `propose_next_stage`, `run_brew_loop`.
- `brewery_ai/suites.py` — named, shareable eval suites in `eval_suites/`.
