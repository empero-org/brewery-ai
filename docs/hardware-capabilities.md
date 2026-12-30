# Hardware capabilities Brewery uses

What newer GPUs and accelerator stacks offer, and where Brewery uses it. Every feature here is gated on a capability
probe (`src/brewery_ai/hardware/kernels.py`). When the GPU or library can't run it, Brewery warns and falls back to the
plain bf16 path.

## Precision

| Format | Needs | How Brewery uses it |
|---|---|---|
| `bf16` / `fp16` / `fp32` | any GPU | default (`auto` picks bf16 when the GPU supports it) |
| `fp8` | sm89+ (Ada, Hopper, Blackwell) + `torchao` | `convert_to_float8_training`, rowwise on sm90/sm100, tensorwise on sm89/sm120 |
| `mxfp8` | Blackwell (sm100+) + `torchao` | quantisation-aware training (fake-quantised, bf16 compute) |
| `nvfp4` | Blackwell (sm100+) + `torchao` | quantisation-aware training for NVFP4 deployment |

Set it with `runtime.precision`: `fp8`, `mxfp8`, `nvfp4` fall back to bf16
with a warning when the GPU or the library cannot run them. The estimator gives fp8 a 1.5x
speed factor on fp8-capable cards and charges the QAT formats a small 5% overhead.

## Attention kernels

| `attn_implementation` | Needs |
|---|---|
| `sdpa` (default), `eager` | anything |
| `flash_attention_2` | Ampere+ and the `flash-attn` package |
| `flash_attention_3` | Hopper and `flash-attn-3` (`flash_attn_interface`) |
| `flash_attention_4` | Blackwell and the `flash-attn-4` package |
| `flex_attention` | PyTorch 2.5+ and Triton |

`--attn auto` picks the newest kernel installed for the GPU. An explicit choice this machine
cannot run warns and falls back to sdpa.

### Triton build requirements

Triton compiles a small C extension the first time it is used, and that build needs the Python
development headers (`Python.h`): `python3-dev` on Debian/Ubuntu, `python3-devel` on Fedora. Without
them, `flex_attention` fails with `fatal error: Python.h: No such file or directory`. `brewery doctor`
reports this. Triton also needs a **writable** cache directory (`~/.triton/cache` by default, or
`TRITON_CACHE_DIR`); if an earlier run left it owned by another user, point `TRITON_CACHE_DIR` at a
directory you own.

`brewery doctor --fix` fixes both. It gets the headers without root: on
Debian/Ubuntu it fetches the matching `libpython3.x-dev` package with `apt download` (which needs
neither root nor a password) and unpacks it into `~/.config/brewery-ai/python-headers/`, then points
the workers at it through `CPATH`. A cache directory it cannot write is replaced by one in the same
config directory. The training worker prepares its own environment before it compiles anything, so
this also works on a remote machine. The headers are matched on the **exact
interpreter version**, because a `Python.h` from another patch release disagrees about the ABI.

Nothing is downloaded when the machine already has the headers, and a failed download is remembered
rather than retried on every run.

## Fused kernels and batching

- **Liger kernels** (`runtime.liger` / `--liger`): fused linear cross-entropy, RMSNorm, RoPE and
  SwiGLU through `liger-kernel`. When Liger is on, its fused linear CE replaces the chunked CE
  trainer.
- **Sequence packing** (`runtime.packing`): batches are concatenated into one flat row with
  per-sample position ids (the flash-attention varlen path derives `cu_seqlens` from them). Needs a
  flash-attention backend; sdpa would let packed samples attend to each other, so packing is
  refused (with a warning) otherwise.
- **Memory**: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set for CUDA runs;
  `runtime.activation_offload` parks autograd-saved activations on the CPU between forward and
  backward.

## Multi-GPU

- `torchrun` launches one worker per GPU; `distributed_strategy()` picks DDP (small dense
  models, QLoRA) or FSDP2 sharding (full fine-tunes, 7B+ models, MoE experts).
- `interconnect_type()` reads `nvidia-smi topo -m`: NVLink gets a 0.95 scaling factor, PCIe 0.8
  in the time estimate.
- `runtime.context_parallel` splits the sequence across GPUs when the transformers build exposes
  `context_parallel_size`; the estimator divides activations, logits and time by it.

## Apple Silicon and AMD

- MLX backend: LoRA, 4-bit quantised QLoRA (`quantize=True`), and GRPO through `mlx-lm`.
- `mps_support()` probes PyTorch's MPS backend (available, bf16, compile); `torch.compile` is
  skipped on MPS with a warning.
- ROCm: QLoRA through the multi-backend bitsandbytes build; fp8 through torchao on CDNA3.

## Estimator calibration and `torch.compile`

- **Calibration**: finished runs append predicted-vs-measured memory/time samples to
  `calibration.jsonl`; `brewery calibrate` prints the report (MAPE/MAE, over/under-predicted,
  per-model factors) and `brewery estimate` applies the median measured/predicted factors when
  samples match the model/objective/method, falling back to all samples. Measured on the RTX
  5070 Ti Laptop: Quark-150M LoRA runs use about 0.55x the raw memory estimate, and SDXL LoRA
  fits 12 GB (5.78 GB peak, 60 steps); Qwen-Image-2.1 needs 20+ GB.
- **`torch.compile` ROI hint**: `brewery estimate` and `brewery train` print a hint once a job has
  at least ~1,600 optimizer steps (measured A/B on Quark-150M: 0.70 s/step default vs 0.50 s/step
  with `--compile`, ~29% faster after a ~327 s compile).
- **Image editing**: `image_edit` ETF pairs (source image + instruction to target image) feed the
  same flow-matching loop with source latents appended to the DiT token sequence. Qwen-Image-Edit
  uses the `[target | source]` layout (no `img_mask`, target block scored) and image-conditioned
  Qwen2.5-VL prompt embeddings; verified on real `Qwen/Qwen-Image-Edit` weights on a DGX Spark GB10
  (2-step LoRA, 512px, bf16, 39.67 GB peak, adapter + previews saved). SDXL LoRA training is
  verified on a 12 GB card.

## Benchmarks

`brewery bench --json` always includes `gpu_key`, `catalog_tflops`, `catalog_vram_gb`, and
`peak_fraction`. For an uncatalogued GPU (for example the DGX Spark GB10), those comparison
fields are `null`; the measured `matmul_tflops` and `memory_gb_s` values are still returned.

## Inference

vLLM is optional (`train/vllm_backend.py`): with `BREWERY_VLLM=1`, `brewery test` and
`brewery eval run` generate every prompt in one batched vLLM call, attaching the LoRA adapter
unmerged and optionally enabling speculative decoding with a draft model. Without vLLM they
fall back to transformers generation.

## MoE

`runtime.moe_aux_loss` turns on the router load-balancing auxiliary loss for MoE models
(`output_router_logits` + `router_aux_loss_coef`). MoE models are sharded with FSDP2 on
multi-GPU; the time estimate uses the active parameter count while memory keeps every
expert.
