# Try this first

A tiny, safe dataset for your first brew: five short question/answer traces in ETF format.

1. Get [try_this_first.jsonl](try_this_first.jsonl): it is in this folder if you cloned the repo, otherwise download it.
2. Start Brewery in a new folder: `brewery new my-first-brew`
3. Tell the brewmaster, with the full path to the file: **“Use /path/to/try_this_first.jsonl and fine-tune a small model on it.”**
4. Pick a small model (for example `Qwen/Qwen3-0.6B` or `Qwen/Qwen3.5-0.8B`) and let the agent build the recipe.
5. Train, then use the taste test to compare the base model with your adapter.

The dataset is intentionally small: it is for checking that the whole loop works, not for
producing a great model. Replace it with your own data when you are ready.
