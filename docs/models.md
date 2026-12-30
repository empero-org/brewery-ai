# Supported models

Generated from `src/brewery_ai/models/profiles/*.yaml` by `scripts/gen_models_doc.py`. Every number below is a
guardrail the agent must stay inside (`propose_training_config` rejects values outside the hard bounds unless the
user grants an expert override; leaving the recommended band only produces a warning).

**max_seq_len is sized from your data**: Brewery measures every training set with the model's own tokenizer and
chat template and picks the smallest power of two that fits ~90% of the examples (at least 512, at most the model's
context window from the tables below). 2048 is only the fallback when no measurement is available.

**Objectives**: text families list every objective their guidelines allow (sft, cpt, dpo, kto, orpo, rm, grpo -
see [objectives.md](objectives.md)); image families train with sft LoRA; embedding families use a contrastive objective.

## Gemma 3

Google's Gemma 3 (March 2025), from a tiny 270M model up to 27B. 4B and larger can also see images; Brewery fine-tunes the language part and leaves vision untouched. Repos are gated: accept Google's terms on Hugging Face first.

Licence: [Gemma Terms of Use](https://ai.google.dev/gemma/terms)

| Model | Kind | Params (B) | Context | Licence | Notes |
|---|---|---|---|---|---|
| `google/gemma-3-270m-it` | instruct | 0.268 | 32768 | gemma | recommended, gated |
| `google/gemma-3-1b-it` | instruct | 1 | 32768 | gemma | gated |
| `google/gemma-3-4b-it` | instruct | 4.3 | 131072 | gemma | recommended, gated |
| `google/gemma-3-12b-it` | instruct | 12.19 | 131072 | gemma | gated |
| `google/gemma-3-27b-it` | instruct | 27.43 | 131072 | gemma | gated |
| `google/gemma-3-270m` | base | 0.268 | 32768 | gemma | gated |
| `google/gemma-3-1b-pt` | base | 1 | 32768 | gemma | gated |
| `google/gemma-3-4b-pt` | base | 4.3 | 131072 | gemma | gated |
| `google/gemma-3-12b-pt` | base | 12.19 | 131072 | gemma | gated |

Guidelines (first variant; individual variants may override):

| Objective | Method | Learning rate | Rank | Epochs / steps | Effective batch | Extra |
|---|---|---|---|---|---|---|
| sft | lora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–64) | **2** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| sft | qlora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–64) | **2** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| sft | full | **5e-05** (rec. 1e-05–0.0001) [1e-07…0.0001] | – | **2** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| cpt | lora | **0.0001** (rec. 3e-05–0.0002) [1e-06…0.001] | **64** (rec. 16–128) | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| cpt | qlora | **0.0001** (rec. 3e-05–0.0002) [1e-06…0.001] | **64** (rec. 16–128) | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| cpt | full | **2e-05** (rec. 5e-06–5e-05) [1e-07…0.0001] | – | **1** (rec. 1–2) [0.1…10] | **64** (rec. 32–256) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| dpo | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| dpo | qlora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| dpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | qlora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| rm | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| rm | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| rm | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |

Notes:

- Needs a GPU with bf16 (RTX 30xx/40xx/50xx, A100, H100, L4, ...). On T4/V100 Gemma's activations overflow fp16.
- Gemma 3 has no native tool-calling or thinking format; Brewery teaches tool calls as <tool_call> JSON blocks and reasoning as inline <think> blocks.
- There is no system role: the system prompt is merged into the first user turn by the chat template.
- Terms of Use: derivatives must pass on Google's use restrictions and include a NOTICE file. Brewery's packager writes both.
- Gemma's 262k vocabulary makes the logits large; keep sequence length and batch moderate on small GPUs.

## Gemma 4

Google's Gemma 4 (April 2026): Apache-2.0, native system role, thinking mode and tool calling. E2B/E4B are efficient on-device models, 12B/31B dense, 26B-A4B a mixture of experts. Brewery fine-tunes the language part; vision/audio stay as-is.

Licence: [Apache License 2.0](https://ai.google.dev/gemma/docs/gemma_4_license)

| Model | Kind | Params (B) | Context | Licence | Notes |
|---|---|---|---|---|---|
| `google/gemma-4-E2B-it` | instruct | 5.12 | 131072 | apache-2.0 | recommended |
| `google/gemma-4-E4B-it` | instruct | 8 | 131072 | apache-2.0 | recommended |
| `google/gemma-4-12B-it` | instruct | 11.95 | 262144 | apache-2.0 |  |
| `google/gemma-4-26B-A4B-it` | instruct | 25.8 (3.8 active) | 262144 | apache-2.0 |  |
| `google/gemma-4-31B-it` | instruct | 31.27 | 262144 | apache-2.0 |  |
| `google/gemma-4-E2B` | base | 5.12 | 131072 | apache-2.0 |  |
| `google/gemma-4-E4B` | base | 8 | 131072 | apache-2.0 |  |

Guidelines (first variant; individual variants may override):

| Objective | Method | Learning rate | Rank | Epochs / steps | Effective batch | Extra |
|---|---|---|---|---|---|---|
| sft | lora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–32) | **2** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| sft | qlora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–64) | **2** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| sft | full | **1e-05** (rec. 2e-06–3e-05) [1e-07…0.0001] | – | **2** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| cpt | lora | **0.0001** (rec. 3e-05–0.0002) [1e-06…0.001] | **64** (rec. 16–128) | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| cpt | qlora | **0.0001** (rec. 3e-05–0.0002) [1e-06…0.001] | **64** (rec. 16–128) | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| cpt | full | **2e-05** (rec. 5e-06–5e-05) [1e-07…0.0001] | – | **1** (rec. 1–2) [0.1…10] | **64** (rec. 32–256) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| dpo | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–32) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| dpo | qlora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| dpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–32) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | qlora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–32) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| rm | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–32) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| rm | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| rm | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–32) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |

Notes:

- Needs a GPU with bf16; FlashAttention-2 does not support Gemma 4's 512-dim global heads, so Brewery uses PyTorch SDPA.
- Tool results render inside the model's own turn; Brewery masks them out of the loss so the model only learns its own calls and answers.
- To keep thinking ability, keep at least ~75% of samples with reasoning traces, or train without thinking entirely.

## Llama 3.x

Meta's Llama 3.1 / 3.2 / 3.3 text models. Very widely supported by tools and runtimes. Repos are gated: accept Meta's license on Hugging Face first.

Licence: [Llama 3.1 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE)

| Model | Kind | Params (B) | Context | Licence | Notes |
|---|---|---|---|---|---|
| `meta-llama/Llama-3.2-1B-Instruct` | instruct | 1.236 | 131072 | llama3.2 | recommended, gated |
| `meta-llama/Llama-3.2-3B-Instruct` | instruct | 3.213 | 131072 | llama3.2 | recommended, gated |
| `meta-llama/Llama-3.1-8B-Instruct` | instruct | 8.03 | 131072 | llama3.1 | recommended, gated |
| `meta-llama/Llama-3.1-70B-Instruct` | instruct | 70.55 | 131072 | llama3.1 | gated |
| `meta-llama/Llama-3.3-70B-Instruct` | instruct | 70.55 | 131072 | llama3.3 | gated |
| `meta-llama/Llama-3.2-1B` | base | 1.236 | 131072 | llama3.2 | gated |
| `meta-llama/Llama-3.2-3B` | base | 3.213 | 131072 | llama3.2 | gated |
| `meta-llama/Llama-3.1-8B` | base | 8.03 | 131072 | llama3.1 | gated |

Guidelines (first variant; individual variants may override):

| Objective | Method | Learning rate | Rank | Epochs / steps | Effective batch | Extra |
|---|---|---|---|---|---|---|
| sft | lora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–64) | **2** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| sft | qlora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–64) | **2** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| sft | full | **1e-05** (rec. 2e-06–3e-05) [1e-07…0.0001] | – | **2** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| cpt | lora | **0.0001** (rec. 3e-05–0.0002) [1e-06…0.001] | **64** (rec. 16–128) | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| cpt | qlora | **0.0001** (rec. 3e-05–0.0002) [1e-06…0.001] | **64** (rec. 16–128) | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| cpt | full | **2e-05** (rec. 5e-06–5e-05) [1e-07…0.0001] | – | **1** (rec. 1–2) [0.1…10] | **64** (rec. 32–256) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| dpo | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| dpo | qlora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| dpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | qlora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| rm | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| rm | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| rm | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |

Notes:

- License: a published fine-tune must have a name starting with 'Llama', show 'Built with Llama', and ship a copy of the license. Brewery's packager handles all three.
- Llama has no native reasoning format: reasoning traces are taught as inline <think>...</think> blocks (or dropped, if you prefer).
- The Llama chat template allows one tool call per assistant turn; traces with parallel calls are skipped.
- Base (non-instruct) models have untrained chat-control tokens. Brewery initialises them to the mean embedding before training.

## Quark 150M

Empero's research-grade 150M hybrid-attention language model: 16 layers alternating sliding-window attention (window 256) with a global-attention layer every fourth, short-conv local mixers, value residuals, and YaRN context scaling up to 1M tokens on the post-trained variants. The architecture ships as remote code in the model repos (QuarkForCausalLM), so this family loads with trust_remote_code instead of a bundled transformers model class.

Licence: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

| Model | Kind | Params (B) | Context | Licence | Notes |
|---|---|---|---|---|---|
| `empero-ai/Quark-150M-128K-Base` | base | 0.165 | 131072 | apache-2.0 | recommended |
| `empero-ai/Quark-150M-32K-Base` | base | 0.165 | 32768 | apache-2.0 |  |
| `empero-ai/Quark-150M-32K-Raw` | base | 0.165 | 4096 | apache-2.0 |  |
| `empero-ai/Quark-150M-128K-Zero` | thinking | 0.165 | 131072 | apache-2.0 |  |
| `empero-ai/Quark-150M-1M-SFT` | instruct | 0.165 | 1048576 | apache-2.0 |  |
| `empero-ai/Quark-150M-1M-RL` | instruct | 0.165 | 1048576 | apache-2.0 |  |

Guidelines (first variant; individual variants may override):

| Objective | Method | Learning rate | Rank | Epochs / steps | Effective batch | Extra |
|---|---|---|---|---|---|---|
| sft | lora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–64) | **2** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| sft | qlora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–64) | **2** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| sft | full | **1e-05** (rec. 2e-06–3e-05) [1e-07…0.0001] | – | **2** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| cpt | lora | **0.0001** (rec. 3e-05–0.0002) [1e-06…0.001] | **64** (rec. 16–128) | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| cpt | qlora | **0.0001** (rec. 3e-05–0.0002) [1e-06…0.001] | **64** (rec. 16–128) | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| cpt | full | **2e-05** (rec. 5e-06–5e-05) [1e-07…0.0001] | – | **1** (rec. 1–2) [0.1…10] | **64** (rec. 32–256) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| dpo | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| dpo | qlora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| dpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | qlora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| rm | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| rm | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| rm | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |

Notes:

- trust_remote_code: loading executes modeling_quark.py from the model repo, so only point this family at repos you trust - the empero-ai Quark repos are Empero's own. The flag is declared per-family here and never enabled implicitly.
- Research artifact: the Quark cards state these models are for research on small language models, not products, and their safety has not been evaluated. Do not deploy without your own evaluation and safeguards.
- k and v are fused into kv_proj; the MLP is a single w_gate_up projection; the short-conv mixers (in_proj/out_proj) are deliberately left out of the LoRA presets.
- eos covers <|endoftext|>, [/ASSISTANT] and [/TOOL_CALL]; pad is <|pad|>. Verified end-to-end (load, LoRA SFT, generation) on an RTX 5070 Ti laptop GPU with transformers 5.17.
- No gradient checkpointing (declared in loading): Brewery sizes the micro-batch for the larger no-checkpointing activations, so a 1024-token SFT step fits a 12 GB laptop GPU without spilling into system memory.

## Qwen3

Dense Qwen3 models (April 2025, plus the 2507 refresh). Strong all-rounders with a "hybrid thinking" mode: the same model can answer with or without a <think> block.

Licence: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

| Model | Kind | Params (B) | Context | Licence | Notes |
|---|---|---|---|---|---|
| `Qwen/Qwen3-0.6B` | instruct | 0.6 | 40960 | apache-2.0 | recommended |
| `Qwen/Qwen3-1.7B` | instruct | 1.72 | 40960 | apache-2.0 |  |
| `Qwen/Qwen3-4B` | instruct | 4.02 | 40960 | apache-2.0 |  |
| `Qwen/Qwen3-4B-Instruct-2507` | instruct | 4.02 | 262144 | apache-2.0 | recommended |
| `Qwen/Qwen3-4B-Thinking-2507` | thinking | 4.02 | 262144 | apache-2.0 |  |
| `Qwen/Qwen3-8B` | instruct | 8.19 | 40960 | apache-2.0 | recommended |
| `Qwen/Qwen3-14B` | instruct | 14.77 | 40960 | apache-2.0 |  |
| `Qwen/Qwen3-32B` | instruct | 32.76 | 40960 | apache-2.0 |  |
| `Qwen/Qwen3-0.6B-Base` | base | 0.6 | 32768 | apache-2.0 |  |
| `Qwen/Qwen3-1.7B-Base` | base | 1.72 | 32768 | apache-2.0 |  |
| `Qwen/Qwen3-4B-Base` | base | 4.02 | 32768 | apache-2.0 |  |
| `Qwen/Qwen3-8B-Base` | base | 8.19 | 32768 | apache-2.0 |  |
| `Qwen/Qwen3-14B-Base` | base | 14.77 | 32768 | apache-2.0 |  |

Guidelines (first variant; individual variants may override):

| Objective | Method | Learning rate | Rank | Epochs / steps | Effective batch | Extra |
|---|---|---|---|---|---|---|
| sft | lora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–64) | **2** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| sft | qlora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–64) | **2** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| sft | full | **1e-05** (rec. 2e-06–3e-05) [1e-07…0.0001] | – | **2** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| cpt | lora | **0.0001** (rec. 3e-05–0.0002) [1e-06…0.001] | **64** (rec. 16–128) | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| cpt | qlora | **0.0001** (rec. 3e-05–0.0002) [1e-06…0.001] | **64** (rec. 16–128) | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| cpt | full | **2e-05** (rec. 5e-06–5e-05) [1e-07…0.0001] | – | **1** (rec. 1–2) [0.1…10] | **64** (rec. 32–256) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| dpo | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| dpo | qlora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| dpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | qlora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| rm | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| rm | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| rm | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |

Notes:

- Hybrid thinking: answers without reasoning get an empty <think></think> block from the chat template; Brewery excludes it from the loss.
- To keep thinking ability, keep at least ~75% of samples with reasoning traces; training only on plain answers weakens thinking mode.
- Multi-turn conversations with reasoning in several turns are split into one sample per turn, because the template drops earlier reasoning.

## Qwen3.5

Qwen3.5 dense models (Feb 2026) and architecture-identical successors (Qwen3.6, Qwen3.8, Empero distills). Hybrid attention: 3 of every 4 layers use Gated DeltaNet linear attention, so long contexts are cheap. 262K native context, thinking by default (>=4B).

Licence: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

| Model | Kind | Params (B) | Context | Licence | Notes |
|---|---|---|---|---|---|
| `Qwen/Qwen3.5-0.8B` | instruct | 0.75 | 262144 | apache-2.0 | recommended |
| `Qwen/Qwen3.5-2B` | instruct | 1.88 | 262144 | apache-2.0 |  |
| `Qwen/Qwen3.5-4B` | instruct | 4.21 | 262144 | apache-2.0 | recommended |
| `Qwen/Qwen3.5-9B` | instruct | 8.95 | 262144 | apache-2.0 | recommended |
| `Qwen/Qwen3.5-27B` | instruct | 26.9 | 262144 | apache-2.0 |  |
| `Qwen/Qwen3.6-27B` | instruct | 26.9 | 262144 | apache-2.0 |  |
| `Qwen/Qwen3.8-27B` | instruct | 26.9 | 262144 | apache-2.0 |  |
| `Qwen/Qwen3.5-0.8B-Base` | base | 0.75 | 262144 | apache-2.0 |  |
| `Qwen/Qwen3.5-2B-Base` | base | 1.88 | 262144 | apache-2.0 |  |
| `Qwen/Qwen3.5-4B-Base` | base | 4.21 | 262144 | apache-2.0 |  |
| `Qwen/Qwen3.5-9B-Base` | base | 8.95 | 262144 | apache-2.0 |  |
| `empero-ai/Qwen3.8-9B-Distill` | instruct | 8.95 | 262144 | apache-2.0 | Empero |
| `empero-ai/Qwen3.8-4B-Distill` | instruct | 4.21 | 262144 | apache-2.0 | Empero |
| `empero-ai/Qwen3.8-2B-Distill` | instruct | 1.88 | 262144 | apache-2.0 | Empero |
| `empero-ai/Qwythos-9B-v2` | instruct | 8.95 | 1048576 | apache-2.0 | Empero |
| `empero-ai/Qwythos-27B-v1` | instruct | 26.9 | 1048576 | apache-2.0 | Empero |

Guidelines (first variant; individual variants may override):

| Objective | Method | Learning rate | Rank | Epochs / steps | Effective batch | Extra |
|---|---|---|---|---|---|---|
| sft | lora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–64) | **2** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| sft | qlora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–64) | **2** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| sft | full | **1e-05** (rec. 2e-06–3e-05) [1e-07…0.0001] | – | **2** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| cpt | lora | **0.0001** (rec. 3e-05–0.0002) [1e-06…0.001] | **64** (rec. 16–128) | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| cpt | qlora | **0.0001** (rec. 3e-05–0.0002) [1e-06…0.001] | **64** (rec. 16–128) | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| cpt | full | **2e-05** (rec. 5e-06–5e-05) [1e-07…0.0001] | – | **1** (rec. 1–2) [0.1…10] | **64** (rec. 32–256) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| dpo | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| dpo | qlora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| dpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | qlora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| rm | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| rm | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| rm | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | full | **5e-07** (rec. 1e-07–5e-06) [1e-08…2e-05] | – | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 512–8192 |

Notes:

- Brewery trains the text model only: the vision encoder and the multi-token-prediction head are dropped on load, so exports are text-only Qwen3_5ForCausalLM checkpoints.
- The default LoRA targets include the Gated DeltaNet projections (in_proj_qkv, in_proj_z, out_proj), which make up 75% of the token-mixing layers. 'classic' targets only attention + MLP like Unsloth.
- Install flash-linear-attention on the training machine (Brewery does it automatically). Without it the linear-attention layers fall back to a much slower PyTorch path.
- Tool calls use Qwen's XML format and tool arguments must be JSON objects.
- Small Qwen3.5 repos ship no generation_config.json; Brewery writes one with the right stop tokens when exporting.

## Qwen3.5 MoE

Sparse mixture-of-experts Qwen3.5 (35B total, ~3.5B active per token). Fast inference for its quality, but every expert has to sit in GPU memory while training.

Licence: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

| Model | Kind | Params (B) | Context | Licence | Notes |
|---|---|---|---|---|---|
| `Qwen/Qwen3.5-35B-A3B` | instruct | 34.66 (3.46 active) | 262144 | apache-2.0 | recommended |
| `Qwen/Qwen3.6-35B-A3B` | instruct | 34.66 (3.46 active) | 262144 | apache-2.0 |  |
| `Qwen/Qwen3.5-35B-A3B-Base` | base | 34.66 (3.46 active) | 262144 | apache-2.0 |  |
| `empero-ai/Qwen3.8-35B-A3B-Distill` | instruct | 34.66 (3.46 active) | 262144 | apache-2.0 | Empero |

Guidelines (first variant; individual variants may override):

| Objective | Method | Learning rate | Rank | Epochs / steps | Effective batch | Extra |
|---|---|---|---|---|---|---|
| sft | lora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–32) | **2** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| sft | qlora | not allowed | | | | QLoRA keeps the frozen base model in 4-bit NF4. It needs an NVIDIA GPU (bitsandbytes) and is slower than LoRA. bitsandby |
| sft | full | not allowed | | | | Full fine-tuning updates every weight: best quality ceiling, highest memory, easiest to overfit. Full fine-tuning a 35B  |
| cpt | lora | **0.0001** (rec. 3e-05–0.0002) [1e-06…0.001] | **64** (rec. 16–128) | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| cpt | qlora | not allowed | | | | QLoRA keeps the frozen base model in 4-bit NF4. It needs an NVIDIA GPU (bitsandbytes) and is slower than LoRA. bitsandby |
| cpt | full | not allowed | | | | Full fine-tuning updates every weight: best quality ceiling, highest memory, easiest to overfit. Full fine-tuning a 35B  |
| dpo | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–32) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| dpo | qlora | not allowed | | | | QLoRA keeps the frozen base model in 4-bit NF4. It needs an NVIDIA GPU (bitsandbytes) and is slower than LoRA. bitsandby |
| dpo | full | not allowed | | | | Full fine-tuning updates every weight: best quality ceiling, highest memory, easiest to overfit. Full fine-tuning a 35B  |
| kto | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–32) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | qlora | not allowed | | | | QLoRA keeps the frozen base model in 4-bit NF4. It needs an NVIDIA GPU (bitsandbytes) and is slower than LoRA. bitsandby |
| kto | full | not allowed | | | | Full fine-tuning updates every weight: best quality ceiling, highest memory, easiest to overfit. Full fine-tuning a 35B  |
| orpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–32) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | qlora | not allowed | | | | QLoRA keeps the frozen base model in 4-bit NF4. It needs an NVIDIA GPU (bitsandbytes) and is slower than LoRA. bitsandby |
| orpo | full | not allowed | | | | Full fine-tuning updates every weight: best quality ceiling, highest memory, easiest to overfit. Full fine-tuning a 35B  |
| rm | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–32) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| rm | qlora | not allowed | | | | QLoRA keeps the frozen base model in 4-bit NF4. It needs an NVIDIA GPU (bitsandbytes) and is slower than LoRA. bitsandby |
| rm | full | not allowed | | | | Full fine-tuning updates every weight: best quality ceiling, highest memory, easiest to overfit. Full fine-tuning a 35B  |
| grpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–32) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | qlora | not allowed | | | | QLoRA keeps the frozen base model in 4-bit NF4. It needs an NVIDIA GPU (bitsandbytes) and is slower than LoRA. bitsandby |
| grpo | full | not allowed | | | | Full fine-tuning updates every weight: best quality ceiling, highest memory, easiest to overfit. Full fine-tuning a 35B  |

Notes:

- LoRA trains attention, the Gated DeltaNet projections and the shared expert; the router and the 256 routed experts stay frozen (the stable, recommended setup).
- Expert LoRA (PEFT target_parameters) is available as an expert option but is experimental and multiplies memory use.
- Needs a single GPU with at least 80 GB (A100/H100 80GB, H200, B200, RTX PRO 6000 96GB): all 35B weights are loaded in bf16.
- Brewery trains the text model only; exports are text-only checkpoints without the vision encoder and MTP head.

## Qwen3 Embedding

Qwen3-Embedding-0.6B: a text-embedding model for retrieval, semantic search, reranking and classification. Brewery fine-tunes it with a contrastive (InfoNCE / MultipleNegativesRanking) objective on (anchor, positive, negative) ETF triplets via train/embedding.py::run_embedding_training (peft LoRA on the encoder backbone), verified end-to-end on CPU and with real weights on GPU (bf16).

Licence: [Apache 2.0](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/main/LICENSE)

| Model | Kind | Params (B) | Context | Licence | Notes |
|---|---|---|---|---|---|
| `Qwen/Qwen3-Embedding-0.6B` | embedding | 0.6 | – | apache-2.0 | recommended |

Guidelines (first variant; individual variants may override):

| Objective | Method | Learning rate | Rank | Epochs / steps | Effective batch | Extra |
|---|---|---|---|---|---|---|
| embedding | lora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | – | **1** (rec. 1–3) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 128–1024 |
| embedding | qlora | not allowed | | | | QLoRA for embedding encoders is not wired up yet; use LoRA. |
| embedding | full | not allowed | | | | Full fine-tuning of embedding encoders is not wired up yet; use LoRA. |

Notes:

- Contrastive training (P4.2) is implemented: run_embedding_training loads the encoder with AutoModel, applies a peft LoRA and trains on ETF 'embedding' triplets (InfoNCE, in-batch + explicit negatives), saving the adapter + embedding_config.json.
- Embedding data is (anchor, positive, negative) triplets; in-batch negatives are the default (see train/rl_losses.py::contrastive_loss).

## Qwen4 MoE

Qwen4-35B-A3B: a sparse mixture-of-experts model (35B parameters, ~3B active, plus n-gram embeddings and MTP) with hybrid linear/full attention and a 1M-token context. Brewery trains the text model with LoRA; the vision tower and MTP head stay frozen.

Licence: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

| Model | Kind | Params (B) | Context | Licence | Notes |
|---|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` | instruct | 56.8 (3 active) | 1048576 | apache-2.0 | recommended |
| `Qwen/Qwen4-35B-A3B-FP8` | instruct | 56.8 (3 active) | 1048576 | apache-2.0 |  |

Guidelines (first variant; individual variants may override):

| Objective | Method | Learning rate | Rank | Epochs / steps | Effective batch | Extra |
|---|---|---|---|---|---|---|
| sft | lora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–32) | **2** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| sft | qlora | **0.0002** (rec. 5e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–64) | **2** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| sft | full | not allowed | | | | Full fine-tuning updates every weight: best quality ceiling, highest memory, easiest to overfit. Full fine-tuning a 56.8 |
| cpt | lora | **0.0001** (rec. 3e-05–0.0002) [1e-06…0.001] | **64** (rec. 16–128) | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| cpt | qlora | **0.0001** (rec. 3e-05–0.0002) [1e-06…0.001] | **64** (rec. 16–128) | **1** (rec. 1–2) [0.1…10] | **32** (rec. 16–128) [1…1024] | max_seq_len **auto**, rec. 1024–8192 |
| cpt | full | not allowed | | | | Full fine-tuning updates every weight: best quality ceiling, highest memory, easiest to overfit. Full fine-tuning a 56.8 |
| dpo | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–32) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| dpo | qlora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| dpo | full | not allowed | | | | Full fine-tuning updates every weight: best quality ceiling, highest memory, easiest to overfit. Full fine-tuning a 56.8 |
| kto | lora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–32) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | qlora | **5e-06** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–3) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| kto | full | not allowed | | | | Full fine-tuning updates every weight: best quality ceiling, highest memory, easiest to overfit. Full fine-tuning a 56.8 |
| orpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–32) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | β **0.1** (rec. 0.05–0.5) [0.01…1]; max_seq_len **auto**, rec. 512–8192 |
| orpo | full | not allowed | | | | Full fine-tuning updates every weight: best quality ceiling, highest memory, easiest to overfit. Full fine-tuning a 56.8 |
| rm | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–32) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| rm | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| rm | full | not allowed | | | | Full fine-tuning updates every weight: best quality ceiling, highest memory, easiest to overfit. Full fine-tuning a 56.8 |
| grpo | lora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–32) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | qlora | **1e-05** (rec. 1e-06–5e-05) [1e-07…0.0001] | **16** (rec. 8–64) | **1** (rec. 1–2) [0.1…10] | **16** (rec. 8–64) [1…1024] | max_seq_len **auto**, rec. 512–8192 |
| grpo | full | not allowed | | | | Full fine-tuning updates every weight: best quality ceiling, highest memory, easiest to overfit. Full fine-tuning a 56.8 |

Notes:

- LoRA trains attention, the Gated DeltaNet projections and the shared expert; the router and the 256 routed experts stay frozen.
- Needs a GPU with at least 121 GB (DGX Spark GB10, H200, B200, RTX PRO 6000 96GB may be tight): all weights are loaded in bf16.
- Brewery trains the text model only; exports are text-only checkpoints without the vision encoder and MTP head.

## Qwen-Image

Qwen-Image 2.1 (September 2026): a 7B single-stream diffusion transformer with a Qwen3-VL-8B text encoder. Excellent at rendering text inside images, outputs RGBA. Brewery trains LoRA adapters that teach it a style, a character or an object.

Licence: [Qwen Research License (non-commercial)](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE)

| Model | Kind | Params (B) | Context | Licence | Notes |
|---|---|---|---|---|---|
| `Qwen/Qwen-Image-2.1` | image | 7.115 | – | qwen-research | recommended |

Guidelines (first variant; individual variants may override):

| Objective | Method | Learning rate | Rank | Epochs / steps | Effective batch | Extra |
|---|---|---|---|---|---|---|
| sft | lora | **0.0001** (rec. 5e-05–0.00015) [1e-06…0.0003] | **16** (rec. 8–64) | **1000** (rec. 300–2500) [50…10000] | **1** (rec. 1–8) [1…64] | resolution **1024** |
| sft | qlora | **0.0001** (rec. 5e-05–0.00015) [1e-06…0.0003] | **16** (rec. 8–64) | **1000** (rec. 300–2500) [50…10000] | **1** (rec. 1–8) [1…64] | resolution **1024** |
| sft | full | not allowed | | | | Full fine-tuning of image models is not supported in this version; use LoRA. |

Notes:

- LICENSE: Qwen-Image 2.1 is NON-COMMERCIAL (Qwen Research License). LoRAs trained on it, and images made with them, may not be sold or used commercially. Published LoRAs must show 'Built with Qwen' and include the license.
- Use 10-50 good, varied images. Give every image a caption that describes it, plus one unique trigger word (e.g. 'sks corgi').
- Less is more: outputs start to drift after ~1000 steps at lr 1e-4, and lr 3e-4 visibly damages unrelated prompts. Check samples every ~250 steps.
- Needs an NVIDIA GPU with bf16 and 24 GB+. On 24 GB cards use QLoRA (4-bit transformer) or train at 512px.
- Never train on photos of real people without their permission, and never on anyone under 18.

## Qwen-Image-Edit

Qwen-Image-Edit (August 2025): the instruction-editing sibling of Qwen-Image, a 20B single-stream diffusion transformer with a Qwen2.5-VL text encoder. Brewery trains LoRA adapters on ETF image_edit pairs (source image + instruction -> target image); the DiT sees [target | source] tokens and only the target block is scored.

Licence: [Apache License 2.0](https://huggingface.co/Qwen/Qwen-Image-Edit/blob/main/LICENSE)

| Model | Kind | Params (B) | Context | Licence | Notes |
|---|---|---|---|---|---|
| `Qwen/Qwen-Image-Edit` | image | 20.4 | – | apache-2.0 | recommended |

Guidelines (first variant; individual variants may override):

| Objective | Method | Learning rate | Rank | Epochs / steps | Effective batch | Extra |
|---|---|---|---|---|---|---|
| sft | lora | **0.0001** (rec. 5e-05–0.00015) [1e-06…0.0003] | **16** (rec. 8–64) | **1000** (rec. 300–2500) [50…10000] | **1** (rec. 1–8) [1…64] | resolution **1024** |
| sft | qlora | **0.0001** (rec. 5e-05–0.00015) [1e-06…0.0003] | **16** (rec. 8–64) | **1000** (rec. 300–2500) [50…10000] | **1** (rec. 1–8) [1…64] | resolution **1024** |
| sft | full | not allowed | | | | Full fine-tuning of image models is not supported in this version; use LoRA. |

Notes:

- Train on ETF image_edit records: {"source_image": "before.png", "instruction": "make it snowy", "target_image": "after.png"}. The instruction becomes the caption.
- Needs an NVIDIA GPU with bf16 and 24 GB+ (QLoRA or 512px on smaller cards). The 20B transformer is ~41 GB in bf16.
- Verified on real weights on a DGX Spark GB10 (121 GB unified memory): see docs/hardware-capabilities.md.

## SDXL

SDXL 1.0 base: a latent-diffusion text-to-image model (~2.6B UNet + VAE + two CLIP-style text encoders). Brewery trains LoRA adapters that teach it a style, a character or an object. The image preview + /gallery machinery is model-agnostic and works for any image family; the pipeline / LoRA-target config below is verified against diffusers 0.43 (the classes exist, and to_q/to_k/to_v/to_out.0/conv_in/conv_out are real UNet modules peft can target). train/image.py carries a dedicated SDXL path (dual-encoder caption caching, DDPM epsilon loss with text_embeds + time_ids conditioning, unet-prefixed LoRA saving); a real run needs the ~7 GB of weights on a GPU.

Licence: [CreativeML Open RAIL++-M License](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md)

| Model | Kind | Params (B) | Context | Licence | Notes |
|---|---|---|---|---|---|
| `stabilityai/stable-diffusion-xl-base-1.0` | image | 2.6 | – | openrail++-m | recommended |

Guidelines (first variant; individual variants may override):

| Objective | Method | Learning rate | Rank | Epochs / steps | Effective batch | Extra |
|---|---|---|---|---|---|---|
| sft | lora | **0.0001** (rec. 5e-05–0.00015) [1e-06…0.0003] | **16** (rec. 8–64) | **1000** (rec. 300–2500) [50…10000] | **1** (rec. 1–8) [1…64] | resolution **1024** |
| sft | qlora | **0.0001** (rec. 3e-05–0.0003) [1e-06…0.001] | **16** (rec. 8–64) | **1500** (rec. 500–4000) [50…20000] | **1** (rec. 1–8) [1…64] | resolution **1024** |
| sft | full | not allowed | | | | Full fine-tuning of image models is not supported in this version; use LoRA. |

Notes:

- Config verified against diffusers 0.43.0 (tests/test_sdxl_profile.py): the pipeline/VAE/UNet classes exist and both LoRA presets map to real UNet2DConditionModel modules peft injects. The SDXL training path in train/image.py is implemented and unit-covered (tests/test_sdxl_training.py): dual-encoder caption caching, DDPM epsilon loss with text_embeds + time_ids conditioning, unet-subfolder loading, unet-prefixed LoRA saving, and preview rendering.
- Use 10-50 good, varied images, each with a caption plus one unique trigger word (e.g. 'sks corgi').
- The VRAM estimator sizes the feature-caching peak from text_encoder_params_b/vae_params_b; with the SDXL values a 512px LoRA estimates ~9 GB (measured 5.78 GB peak on an RTX 5070 Ti laptop GPU). The image formula stays conservative for UNet architectures - it was calibrated on Qwen-Image's double-stream DiT.

