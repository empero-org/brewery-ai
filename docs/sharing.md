# Reusing and sharing: recipes, profiles, data on-ramps, tutorials

A **recipe** captures a whole training setup so someone else can reproduce it. The **profile registry**
lets the community add model families. **Data on-ramps** turn the formats people already have into ETF,
and **tutorials** walk you through a common goal.

## Recipes

A recipe clones a finished setup — base model, objective, hyperparameters, the eval suite, even the
guidance — minus your private data, so a teammate (or a stranger) can brew the same thing with
their own ingredients.

```bash
brewery recipe export JOB_ID NAME  # write recipes/NAME.yaml (setup, no user data)
brewery recipe import FILE      # bring one in
brewery recipe list / show NAME
brewery recipe try NAME --training-set SET  # clone it into a proposal on your own data
```

`JOB_ID` can be a registered job ID or a run folder name; direct `brewery train` runs are found under
`runs/` or beside `brewery.yaml`. `try` turns a recipe into a `propose_training_config` proposal you can
edit before anything runs. It never starts a job on its own. Recipes travel with their eval suite, so the imported setup is
gated the same way the original was.

## Community profile registry

Model **profiles** (the YAMLs under `models/profiles/`) carry each family's load config, chat
format, LoRA targets and hyperparameter guardrails. You can add your own without waiting for an
upstream release:

```bash
brewery profiles list / search QUERY
brewery profiles search --category text.moe
brewery profiles add FILE       # validates schema + moderation before it installs
brewery profiles validate / template
brewery profiles export --out profiles.json
```

`brewery doctor` lints every profile (shipped and community) so a malformed one is caught early.
Community proposals are moderated for category, summary, licence, variants, and guidelines/pipeline
metadata; every proposal is archived once per content hash under your config dir's
`profile-archive/`, and legacy profiles without a category load with a warning. User profiles live
in your config dir's `profiles/` folder and can override a shipped family. The schema and lint rules
are documented in [models.md](models.md) and `docs/architecture.md`.

## Data on-ramps (converters)

`brewery etf convert` (and the agent's import
tools) map the formats people already have into ETF:

- **ShareGPT** and **Alpaca** conversation dumps
- **OpenAI / ChatGPT** export JSON (the `chatgpt` layout, with role mapping and thinking-block handling)
- **Markdown / plain text** documents (for CPT)
- **role logs** (e.g. a `role: text` transcript format)

The converter detects the layout, normalises each record through the ETF schema (so bad rows are
reported, not silently dropped), and writes a dataset you can inspect with `preview_dataset` before
training. See [etf.md](etf.md) for the target format.

## Tutorials

`show_tutorial` gives a guided, level-adaptive walkthrough for common goals — a character bot, a
domain expert, a style transfer, a dataset classifier. Explanations scale with your level, from plain
language (🌱 Beginner) to terse and technical (🧪 Expert).
The brewmaster surfaces the right tutorial for the phase you're in.

## See also

- [objectives.md](objectives.md) — what a recipe configures.
- [compute.md](compute.md) — where a recipe's training runs.
- [eval.md](eval.md) — the eval suite a recipe carries with it.
