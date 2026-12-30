"""Text-to-image LoRA training (worker side). Supports Qwen-Image 2.1 (flow matching) and SDXL (DDPM).

The recipe follows diffusers' official ``train_dreambooth_lora_qwenimage21.py``:

1. encode every caption once with the pipeline's own ``encode_prompt`` (it
   returns the *pre-norm* text-encoder states the DiT was trained on), then
   free the 17 GB text encoder;
2. encode every image (RGBA, [-1, 1], aspect-ratio bucketed) with the VAE,
   keep the latent distribution, then free the VAE;
3. train LoRA adapters on the DiT with the flow-matching objective
   ``x_t = (1 - σ)·x0 + σ·ε``, target ``ε - x0``;
4. save the adapter in diffusers format (``pytorch_lora_weights.safetensors``,
   ``transformer.`` key prefix) so diffusers and ComfyUI can both load it.
"""

from __future__ import annotations

import base64
import gc
import io
import json
import math
import pickle
import random
import time
from pathlib import Path
from typing import Any

from brewery_ai.etf.io import iter_records
from brewery_ai.train.config import TrainJob
from brewery_ai.train.status import StatusWriter

SIZE_MULTIPLE = 32
ASPECTS = (1.0, 4 / 3, 3 / 2, 16 / 9)
PIPELINES = {"qwen_image_21": "QwenImage21Pipeline", "qwen_image_edit": "QwenImageEditPipeline", "sdxl": "StableDiffusionXLPipeline"}  # pipeline kind (profile.pipeline.kind) -> diffusers class
TRANSFORMERS = {"qwen_image_21": "QwenImage21Transformer2DModel", "qwen_image_edit": "QwenImageTransformer2DModel", "sdxl": "UNet2DConditionModel"}


def buckets_for(resolution: int) -> list[tuple[int, int]]:
    """~resolution² pixel buckets (height, width), multiples of 32, portrait and landscape."""
    area = resolution * resolution
    out: list[tuple[int, int]] = []
    for ar in ASPECTS:
        w = int(round(math.sqrt(area * ar) / SIZE_MULTIPLE)) * SIZE_MULTIPLE
        h = int(round(math.sqrt(area / ar) / SIZE_MULTIPLE)) * SIZE_MULTIPLE
        for hw in ((h, w), (w, h)):
            if hw not in out:
                out.append(hw)
    return out


def nearest_bucket(height: int, width: int, buckets: list[tuple[int, int]]) -> tuple[int, int]:
    ratio = width / height
    return min(buckets, key=lambda b: abs(math.log((b[1] / b[0]) / ratio)))


def load_image_rgba(path: Path, size: tuple[int, int]):
    """Open → RGBA → cover-resize → center-crop → tensor (4, H, W) in [-1, 1]."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    target_h, target_w = size
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    w, h = img.size
    scale = max(target_h / h, target_w / w)
    img = img.resize((max(target_w, round(w * scale)), max(target_h, round(h * scale))), Image.Resampling.BICUBIC)
    w, h = img.size
    left, top = (w - target_w) // 2, (h - target_h) // 2
    img = img.crop((left, top, left + target_w, top + target_h))
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_image_rgb(path: Path, size: tuple[int, int]):
    """Open -> RGB (transparency flattened onto white) -> cover-resize -> center-crop -> (3, H, W) in [-1, 1]."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    target_h, target_w = size
    img = ImageOps.exif_transpose(Image.open(path))
    if img.mode != "RGB":
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img).convert("RGB")
    w, h = img.size
    scale = max(target_h / h, target_w / w)
    img = img.resize((max(target_w, round(w * scale)), max(target_h, round(h * scale))), Image.Resampling.BICUBIC)
    w, h = img.size
    left, top = (w - target_w) // 2, (h - target_h) // 2
    img = img.crop((left, top, left + target_w, top + target_h))
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def sdxl_time_ids(height: int, width: int) -> list[float]:
    """SDXL's six-value size conditioning (orig, crop, target), normalized the way diffusers does."""
    return [(v / 1000.0 - 1.0) * 2.0 for v in (height, width, 0, 0, height, width)]


def calculate_shift(seq_len: int, base_seq: int = 256, max_seq: int = 8192, base_shift: float = 0.5, max_shift: float = 0.9) -> float:
    m = (max_shift - base_shift) / (max_seq - base_seq)
    return seq_len * m + (base_shift - m * base_seq)


def sample_sigmas(mode: str, batch: int, seq_len: int, scheduler_config: dict[str, Any], generator=None):
    import torch

    if mode == "uniform":
        u = torch.rand(batch, generator=generator)
        n = int(scheduler_config.get("num_train_timesteps", 1000))
        # the scheduler's unshifted training sigmas are a uniform grid on (0, 1]
        return ((u * n).long().clamp(0, n - 1) + 1).float() / n
    u = torch.sigmoid(torch.randn(batch, generator=generator))
    if mode == "logit_normal":
        return u
    mu = calculate_shift(
        seq_len,
        scheduler_config.get("base_image_seq_len", 256),
        scheduler_config.get("max_image_seq_len", 8192),
        scheduler_config.get("base_shift", 0.5),
        scheduler_config.get("max_shift", 0.9),
    )
    return math.exp(mu) / (math.exp(mu) + (1 / u.clamp_min(1e-5) - 1))


def _release_memory() -> None:
    """Return freed GPU memory; callers must drop their own references (``del``) first."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _import_diffusers(kind: str):
    try:
        import diffusers
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("diffusers is not installed on the training machine") from exc
    name_p, name_t = PIPELINES[kind], TRANSFORMERS[kind]
    if not hasattr(diffusers, name_p) or not hasattr(diffusers, name_t):
        raise RuntimeError(
            f"this diffusers version ({diffusers.__version__}) has no {name_p}; {kind} needs a newer diffusers "
            "(Brewery installs a pinned commit when it prepares a server)"
        )
    return getattr(diffusers, name_p), getattr(diffusers, name_t)


# --------------------------------------------------------------------------- #
# caching
# --------------------------------------------------------------------------- #


def _resolve_media(raw: Any, data_path: Path) -> Path | None:
    """Resolve an image path from an ETF record relative to the data file (absolute paths pass through)."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    p = Path(raw.strip())
    return p if p.is_absolute() else data_path.parent / p


def collect_items(job: TrainJob, run_dir: Path) -> list[dict[str, Any]]:
    """Collect training items from an ETF file: plain ``image`` records and ``image_edit`` pairs.

    ``image`` records produce ``{"path", "captions"}`` (caption variants, honouring ``repeat``).
    ``image_edit`` records (P4.4: source image + instruction -> target image) produce the same
    shape for the *target* with the instruction as caption, plus ``"source"``/``"instruction"``
    keys - so instruction-conditioned editing pairs train through the same flow-matching loop.
    Edit records whose ``target_image`` is missing or absent on disk are skipped (the schema
    already warns about them); the empty-set error counts them. Source images are VAE-encoded
    alongside the targets and, for a fully-edit batch, conditioned into the DiT forward by
    :func:`flow_matching_loss` ([text | target | source] tokens); verification on real
    Qwen-Image-Edit weights still needs a big GPU.
    """
    from brewery_ai.paths import resolve_data_file

    data_path = resolve_data_file(job, run_dir)
    if data_path is None:
        raise FileNotFoundError(f"image dataset not found: {job.data.train}")
    items = []
    skipped_edits = 0
    for rec in iter_records(data_path):
        repeat = max(1, int(rec.get("repeat", 1)))
        if "source_image" in rec:  # image_edit
            target = _resolve_media(rec.get("target_image"), data_path)
            if target is None or not target.exists():
                skipped_edits += 1
                continue
            source = _resolve_media(rec.get("source_image"), data_path)
            for _ in range(repeat):
                items.append({"path": target, "captions": [rec["instruction"]], "source": source, "instruction": rec["instruction"]})
            continue
        if "image" not in rec:
            continue
        path = _resolve_media(rec.get("image"), data_path)
        if path is not None and path.exists():
            variants = [c for c in (rec.get("captions") or []) if c] or [rec.get("caption", "")]
            for _ in range(repeat):
                items.append({"path": path, "captions": variants})
    if not items:
        hint = f" ({skipped_edits} image_edit records skipped: missing or absent target_image)" if skipped_edits else ""
        raise RuntimeError(f"no usable samples: no image records with existing image files{hint}")
    return items


def cache_features(job: TrainJob, info: Any, run_dir: Path, items: list[dict[str, Any]], status: StatusWriter, device: str, dtype) -> dict[str, Any]:
    import torch

    pipe_cls, _ = _import_diffusers(info.profile.pipeline.get("kind", "qwen_image_21"))
    settings = job.image
    assert settings is not None
    trigger = (settings.trigger_word or "").strip()
    captions: list[list[str]] = []
    for it in items:
        variants = []
        for cap in it["captions"]:
            cap = cap.strip()
            if trigger and trigger.lower() not in cap.lower():
                cap = f"{trigger}, {cap}" if cap else trigger
            variants.append(cap)
        captions.append(variants)
    unique = sorted({c for vs in captions for c in vs} | {""} | set(settings.sample_prompts))
    kind = info.profile.pipeline.get("kind", "qwen_image_21")
    if kind == "sdxl":
        return _cache_sdxl(info, items, status, device, dtype, captions, unique, settings)
    buckets = buckets_for(settings.resolution)

    embeds_by_item: list[dict[str, tuple[Any, Any]]] | None = None
    if kind == "qwen_image_edit":
        # Qwen-Image-Edit's Qwen2.5-VL prompt encoder conditions on the source image, so each
        # (source image, instruction) pair has its own prompt embedding.
        from PIL import Image

        status.set(state="preparing", message=f"encoding {len(items)} image-conditioned captions with the text encoder")
        from brewery_ai.train import model as tmodel

        pipe = pipe_cls.from_pretrained(info.id, transformer=None, vae=None, torch_dtype=dtype, token=tmodel.hf_token())
        pipe.text_encoder.to(device)
        embeds: dict[str, tuple[Any, Any]] = {}
        embeds_by_item = []
        with torch.no_grad():
            for i, it in enumerate(items):
                with Image.open(it["path"]) as im:
                    w, h = im.size
                size = nearest_bucket(h, w, buckets)
                src = it.get("source")
                img = None
                if src is not None and Path(src).exists():
                    with Image.open(src) as sim:
                        img = sim.convert("RGB").resize((size[1], size[0]))
                per: dict[str, tuple[Any, Any]] = {}
                for cap in [*captions[i], ""]:
                    encoded = pipe.encode_prompt(prompt=cap or "", image=img, device=device)
                    pe, mask = encoded[0], encoded[1]
                    pair = (pe[0].to("cpu", dtype), None if mask is None else mask[0].to("cpu"))
                    per[cap] = pair
                    embeds.setdefault(cap, pair)
                embeds_by_item.append(per)
        del pipe  # the text encoder alone is ~17 GB; drop it before the VAE pass
        _release_memory()
    else:
        status.set(state="preparing", message=f"encoding {len(unique)} captions with the text encoder")
        from brewery_ai.train import model as tmodel

        pipe = pipe_cls.from_pretrained(info.id, transformer=None, vae=None, torch_dtype=dtype, token=tmodel.hf_token())
        pipe.text_encoder.to(device)
        embeds = {}
        with torch.no_grad():
            for cap in unique:
                encoded = pipe.encode_prompt(prompt=cap or "", device=device)
                pe, mask = encoded[0], encoded[1]  # Qwen-Image 2.1 returns 3 values, Qwen-Image-Edit 2
                embeds[cap] = (pe[0].to("cpu", dtype), None if mask is None else mask[0].to("cpu"))
        del pipe  # the text encoder alone is ~17 GB; drop it before the VAE pass
        _release_memory()

    status.set(message=f"encoding {len(items)} images with the VAE")
    import diffusers

    vae_cls = getattr(diffusers, info.profile.pipeline.get("vae_class", "AutoencoderKLQwenImage21"))
    from brewery_ai.train import model as tmodel

    vae = vae_cls.from_pretrained(info.id, subfolder="vae", torch_dtype=dtype, token=tmodel.hf_token()).to(device)
    vae.requires_grad_(False)
    z_dim = vae.config.z_dim
    mean = torch.tensor(vae.config.latents_mean).view(1, z_dim, 1, 1, 1)
    inv_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, z_dim, 1, 1, 1)
    buckets = buckets_for(settings.resolution)
    loader = load_image_rgb if kind == "qwen_image_edit" else load_image_rgba  # Edit's VAE takes 3 channels
    latents = []
    with torch.no_grad():
        for it in items:
            from PIL import Image

            with Image.open(it["path"]) as im:
                w, h = im.size
            size = nearest_bucket(h, w, buckets)
            pixels = loader(it["path"], size).unsqueeze(0).unsqueeze(2).to(device, dtype)
            dist = vae.encode(pixels).latent_dist
            entry: dict[str, Any] = {"mean": dist.mean[0].to("cpu", dtype), "std": dist.std[0].to("cpu", dtype), "bucket": size}
            src = it.get("source")  # image_edit record: encode the source image too (DiT conditioning)
            if src is not None and Path(src).exists():
                sdist = vae.encode(loader(Path(src), size).unsqueeze(0).unsqueeze(2).to(device, dtype)).latent_dist
                entry["source_mean"] = sdist.mean[0].to("cpu", dtype)
                entry["source_std"] = sdist.std[0].to("cpu", dtype)
            latents.append(entry)
    del vae
    _release_memory()
    return {"captions": captions, "embeds": embeds, "embeds_by_item": embeds_by_item, "latents": latents, "latents_mean": mean, "latents_inv_std": inv_std}


def _cache_sdxl(info: Any, items: list[dict[str, Any]], status: StatusWriter, device: str, dtype,
                captions: list[list[str]], unique: list[str], settings: Any) -> dict[str, Any]:
    """SDXL caching: captions through the pipeline's own dual-encoder ``encode_prompt`` (combined
    2048-dim embeds + 1280-dim pooled), 4-channel VAE latents with mean=0 / inv_std=scaling_factor
    so run_image's normalization stays generic, per-bucket ``time_ids``, and source-image latents
    for ``image_edit`` items. SDXL's text encoders are small, so nothing is freed mid-pass."""
    import torch
    from PIL import Image

    pipe_cls, _ = _import_diffusers("sdxl")
    status.set(state="preparing", message=f"encoding {len(unique)} captions with the two text encoders")
    from brewery_ai.train import model as tmodel

    pipe = pipe_cls.from_pretrained(info.id, torch_dtype=dtype, token=tmodel.hf_token())
    embeds: dict[str, tuple[Any, Any]] = {}
    with torch.no_grad():
        for cap in unique:
            pe, _neg, pooled, _npooled = pipe.encode_prompt(prompt=cap or "", device=device, do_classifier_free_guidance=False)
            embeds[cap] = (pe[0].to("cpu", dtype), pooled[0].to("cpu", dtype))

    status.set(message=f"encoding {len(items)} images with the VAE")
    vae = pipe.vae.to(device)
    vae.requires_grad_(False)
    scaling = float(getattr(vae.config, "scaling_factor", 0.13025))
    z_dim = int(getattr(vae.config, "z_dim", 4))
    buckets = buckets_for(settings.resolution)
    latents = []
    with torch.no_grad():
        for it in items:
            with Image.open(it["path"]) as im:
                w, h = im.size
            size = nearest_bucket(h, w, buckets)
            dist = vae.encode(load_image_rgb(it["path"], size).unsqueeze(0).to(device, dtype)).latent_dist
            entry: dict[str, Any] = {"mean": dist.mean[0].to("cpu", dtype), "std": dist.std[0].to("cpu", dtype), "bucket": size}
            src = it.get("source")
            if src is not None and Path(src).exists():
                sdist = vae.encode(load_image_rgb(Path(src), size).unsqueeze(0).to(device, dtype)).latent_dist
                entry["source_mean"] = sdist.mean[0].to("cpu", dtype)
                entry["source_std"] = sdist.std[0].to("cpu", dtype)
            latents.append(entry)
    del pipe
    _release_memory()
    mean = torch.zeros(1, z_dim, 1, 1, dtype=dtype)
    inv_std = torch.full((1, z_dim, 1, 1), scaling, dtype=dtype)
    used = dict.fromkeys(lat["bucket"] for lat in latents)
    time_ids = {b: torch.tensor([sdxl_time_ids(*b)], dtype=dtype) for b in used}
    return {"captions": captions, "embeds": embeds, "latents": latents, "latents_mean": mean, "latents_inv_std": inv_std, "time_ids": time_ids}


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #


def _pad_prompt_batch(pairs: list[tuple[Any, Any]], device, dtype):
    import torch

    length = max(pe.shape[0] for pe, _ in pairs)
    embeds, masks = [], []
    for pe, mask in pairs:
        pad = length - pe.shape[0]
        m = mask if mask is not None else torch.ones(pe.shape[0], dtype=torch.long)
        embeds.append(torch.cat([pe, pe.new_zeros(pad, pe.shape[1])]) if pad else pe)
        masks.append(torch.cat([m, m.new_zeros(pad)]) if pad else m)
    embeds_t = torch.stack(embeds).to(device, dtype)
    mask_t = torch.stack(masks).to(device)
    return embeds_t, (None if bool(mask_t.all()) else mask_t)


def flow_matching_loss(transformer, pipe_cls, x0, prompt_embeds, prompt_mask, sigmas, source_x0=None, *, kind: str = "qwen_image_21"):
    """Rectified-flow loss for one batch of normalized latents ``x0`` with shape (B, C, 1, h, w).

    With ``source_x0`` (an ``image_edit`` batch: source-image latents of the same shape) the source
    is packed and concatenated after the target image tokens and only the target block is scored.
    The layout differs by DiT family:

    * ``qwen_image_21``: ``[text | target | source]`` with an ``img_mask`` span;
    * ``qwen_image_edit``: ``[target | source]`` (no text tokens in the output, no ``img_mask``),
      matching diffusers' ``QwenImageEditPipeline`` (``noise_pred[:, :latents.size(1)]``).

    The plumbing is unit-tested with a stub transformer; the real Qwen-Image-Edit weights are
    exercised by the hardware verification run.
    """
    import torch

    bsz, ch, _, lh, lw = x0.shape
    device = x0.device
    noise = torch.randn_like(x0)
    s = sigmas.view(bsz, 1, 1, 1, 1)
    noisy = (1.0 - s) * x0 + s * noise
    packed = pipe_cls._pack_latents(noisy, batch_size=bsz, num_channels_latents=ch, height=lh, width=lw)
    target_len = packed.shape[1]
    if kind == "qwen_image_edit":
        # Qwen-Image-Edit's img_shapes use the packed latent grid (latent // 2), matching
        # diffusers' `height // vae_scale_factor // 2`.
        grid_h, grid_w = lh // 2, lw // 2
        img_shapes = [[(1, grid_h, grid_w)]] * bsz
        if source_x0 is not None:
            src_packed = pipe_cls._pack_latents(source_x0, batch_size=bsz, num_channels_latents=ch, height=lh, width=lw)
            packed = torch.cat([packed, src_packed], dim=1)
            img_shapes = [[(1, grid_h, grid_w), (1, grid_h, grid_w)]] * bsz
        pred = transformer(
            hidden_states=packed,
            encoder_hidden_states=prompt_embeds,
            encoder_hidden_states_mask=prompt_mask,
            timestep=sigmas.view(bsz),
            img_shapes=img_shapes,
            return_dict=False,
        )[0]
        pred = pred[:, :target_len]  # the DiT emits [target | source]
    else:
        img_mask = torch.cat(
            [
                torch.zeros(bsz, prompt_embeds.shape[1], dtype=torch.bool, device=device),
                torch.ones(bsz, (lh * lw) // 4, dtype=torch.bool, device=device),
            ],
            dim=1,
        )
        img_shapes = [[(1, lh, lw)]] * bsz
        if source_x0 is not None:
            src_packed = pipe_cls._pack_latents(source_x0, batch_size=bsz, num_channels_latents=ch, height=lh, width=lw)
            packed = torch.cat([packed, src_packed], dim=1)
            img_mask = torch.cat([img_mask, torch.ones(bsz, src_packed.shape[1], dtype=torch.bool, device=device)], dim=1)
            img_shapes = [[(1, lh, lw), (1, lh, lw)]] * bsz
        pred = transformer(
            hidden_states=packed,
            encoder_hidden_states=prompt_embeds,
            encoder_hidden_states_mask=prompt_mask,
            timestep=sigmas.view(bsz),
            img_shapes=img_shapes,
            img_mask=img_mask,
            return_dict=False,
        )[0]
        # the DiT emits [text | target | (source)]; score the target image block only
        pred = pred[:, -2 * target_len: -target_len] if source_x0 is not None else pred[:, -packed.shape[1]:]
    pred = pipe_cls._unpack_latents(pred, lh * 16, lw * 16, 16)
    target = noise - x0
    return ((pred.float() - target.float()) ** 2).reshape(bsz, -1).mean(1).mean()


def sdxl_loss(unet, x0, prompt_embeds, pooled, time_ids, timesteps, scheduler):
    """DDPM epsilon-prediction loss for one batch of SDXL latents ``x0`` with shape (B, 4, h, w).

    ``pooled`` is the second text encoder's pooled output and ``time_ids`` the six-value size
    conditioning (see :func:`sdxl_time_ids`); the UNet combines them through its ``text_time``
    addition embedding.
    """
    import torch

    noise = torch.randn_like(x0)
    noisy = scheduler.add_noise(x0, noise, timesteps)
    pred = unet(
        noisy,
        timesteps,
        encoder_hidden_states=prompt_embeds,
        added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids},
        return_dict=False,
    )[0]
    return ((pred.float() - noise.float()) ** 2).reshape(x0.shape[0], -1).mean(1).mean()


def _rng_state_to_json(state: tuple) -> dict[str, Any]:
    """Serialize a ``random.Random`` state as plain JSON data, never pickle."""
    version, internalstate, gauss = state
    return {"python_version": int(version), "python": [list(internalstate), gauss]}


def _rng_state_from_json(saved: dict[str, Any]) -> tuple:
    version = int(saved["python_version"])
    internalstate, gauss = saved["python"]
    return (version, tuple(int(v) for v in internalstate), gauss)


class _NoGlobalsUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"unexpected object {module}.{name} in RNG state")


def _legacy_rng_state_from_base64(blob: str) -> tuple:
    """Decode the legacy base64-pickle RNG state without executing any code.

    Older checkpoints stored ``random.Random.getstate()`` as base64 pickle. A plain
    ``pickle.loads`` on a tampered checkpoint can run arbitrary code when the user
    resumes, so decoding is restricted to plain values; anything that references a
    class is rejected.
    """
    return _NoGlobalsUnpickler(io.BytesIO(base64.b64decode(blob))).load()


def _uniform_conditional_batch(idx, latents, pool, rng):
    """Keep image_edit conditioning meaningful: the DiT source-concat layout needs EVERY sample of
    a batch to carry a source latent, so a mixed draw is resampled wholly from the majority pool
    (source items win ties). Uniform draws pass through unchanged. Only the flow-matching (Qwen)
    path consumes source latents - SDXL ignores them, so the loop skips this for kind == "sdxl".
    """
    has = [latents[i].get("source_mean") is not None for i in idx]
    if all(has) or not any(has):
        return idx
    src_pool = [i for i in pool if latents[i].get("source_mean") is not None]
    plain_pool = [i for i in pool if latents[i].get("source_mean") is None]
    majority = src_pool if sum(has) * 2 >= len(has) else plain_pool
    if not majority:
        return idx
    return [rng.choice(majority) for _ in idx]


def run_image(job: TrainJob, run_dir: Path, status: StatusWriter, resume: bool = False) -> dict[str, Any]:
    import torch
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict

    from brewery_ai.train import model as tmodel

    info = job.resolved_model()
    settings = job.image
    if settings is None:
        raise RuntimeError("image job without image settings")
    if not torch.cuda.is_available():
        raise RuntimeError("text-to-image training needs an NVIDIA GPU")
    device = "cuda"
    precision = tmodel.resolve_precision(job.runtime.precision, info)
    dtype = tmodel.torch_dtype(precision)
    rng = random.Random(job.runtime.seed)
    torch.manual_seed(job.runtime.seed)

    items = collect_items(job, run_dir)
    cache = cache_features(job, info, run_dir, items, status, device, dtype)

    kind = info.profile.pipeline.get("kind", "qwen_image_21")
    status.set(state="loading_model", message=f"loading the {info.variant.label} denoiser", precision=precision)
    pipe_cls, transformer_cls = _import_diffusers(kind)
    load_kwargs: dict[str, Any] = {"subfolder": "unet" if kind == "sdxl" else "transformer", "torch_dtype": dtype}
    if job.method == "qlora":
        from diffusers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype
        )
    transformer = transformer_cls.from_pretrained(info.id, token=tmodel.hf_token(), **load_kwargs)
    transformer.to(device)
    transformer.requires_grad_(False)
    if job.runtime.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    lora = job.lora
    assert lora is not None
    targets = lora.targets if isinstance(lora.targets, list) else info.lora_targets(lora.targets)
    transformer.add_adapter(
        LoraConfig(r=lora.rank, lora_alpha=lora.alpha, lora_dropout=lora.dropout, init_lora_weights="gaussian", target_modules=targets)
    )
    params = [p for p in transformer.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    trainable = sum(p.numel() for p in params)
    status.set(trainable_params=trainable)

    o = job.optim
    from brewery_ai.train.runner import stop_requested, usable_optimizer

    o.optimizer = usable_optimizer(o.optimizer, status)
    if o.optimizer in ("adamw_8bit", "adamw_bnb_8bit", "paged_adamw_8bit"):
        import bitsandbytes as bnb

        optimizer: Any = bnb.optim.AdamW8bit(params, lr=o.learning_rate, weight_decay=o.weight_decay)
    else:
        optimizer = torch.optim.AdamW(params, lr=o.learning_rate, weight_decay=o.weight_decay)
    from transformers import get_scheduler

    max_steps = int(o.max_steps or 1000)
    scheduler = get_scheduler(o.scheduler, optimizer, num_warmup_steps=int(o.warmup_ratio * max_steps), num_training_steps=max_steps)
    from brewery_ai.train.checkpoint import (
        add_checkpoint_entry,
        config_fingerprint,
        get_current_version,
        latest_checkpoint,
        load_training_state,
        prune_checkpoints,
        set_current_version,
        version_for_checkpoint,
    )

    config_hash = config_fingerprint(job.model_dump(mode="json"))
    ckpt_dir = run_dir / "checkpoints"
    start_step = 1
    running = 0.0
    if resume:
        resume_ckpt = latest_checkpoint(run_dir, require_training_state=True)
        if resume_ckpt is None:
            existing = [p for p in ckpt_dir.glob("checkpoint-*") if p.is_dir()]
            if existing:
                raise RuntimeError(f"image resume: no complete checkpoint with exact state in {ckpt_dir}")
        else:
            state = json.loads((Path(resume_ckpt) / "trainer_state.json").read_text(encoding="utf-8"))
            saved_step = int(state["global_step"])
            saved_hash = state.get("config_hash")
            if saved_hash and saved_hash != config_hash:
                raise ValueError("cannot resume image training with a different run configuration")
            _load_lora_weights(transformer, Path(resume_ckpt), kind)
            load_training_state(resume_ckpt, optimizer, scheduler)
            start_step = saved_step + 1
            running = float(state.get("running_loss", 0.0))
            saved_rng = state.get("rng_state")
            if isinstance(saved_rng, dict):
                rng.setstate(_rng_state_from_json(saved_rng))
            elif isinstance(saved_rng, str):
                # Legacy checkpoints stored the state as base64 pickle; decode it with
                # the restricted loader above instead of plain pickle.loads.
                rng.setstate(_legacy_rng_state_from_base64(saved_rng))
            status.set(message=f"resuming image training from step {saved_step}", last_checkpoint_step=saved_step)

    sched_path = _scheduler_config(info.id)
    sched_cfg = json.loads(Path(sched_path).read_text()) if sched_path else {}
    sdxl_scheduler = None
    if kind == "sdxl":
        from diffusers import DDIMScheduler

        try:
            sdxl_scheduler = DDIMScheduler.from_pretrained(info.id, subfolder="scheduler")
        except Exception:  # offline or an unexpected layout: uniform DDPM timesteps still work
            sdxl_scheduler = DDIMScheduler(num_train_timesteps=int(sched_cfg.get("num_train_timesteps", 1000)))
    by_bucket: dict[tuple[int, int], list[int]] = {}
    for i, lat in enumerate(cache["latents"]):
        by_bucket.setdefault(lat["bucket"], []).append(i)
    bucket_keys = list(by_bucket)
    weights = [len(by_bucket[k]) for k in bucket_keys]
    mean = cache["latents_mean"].to(device, dtype)
    inv_std = cache["latents_inv_std"].to(device, dtype)
    empty = cache["embeds"][""]
    embeds_by_item = cache.get("embeds_by_item")

    final_dir = run_dir / "final"
    log_every = max(1, min(job.runtime.logging_steps, max_steps // 50 or 1))
    save_every = job.runtime.save_steps or max(100, max_steps // 4)
    # previews line up with the checkpoints by default, so a good-looking set is a checkpoint you can keep
    preview_every = save_every if settings.sample_every is None else max(0, int(settings.sample_every))
    previews = None
    prompts = preview_prompts(settings, cache["captions"])
    if prompts:
        status.set(state="preparing", message="setting up preview images")
        previews = Previews(pipe_cls, info, transformer, cache["embeds"], prompts, run_dir, status, kind=kind,
                            resolution=settings.resolution, steps=settings.sample_steps, device=device, dtype=dtype,
                            source_image=next((it.get("source") for it in items if it.get("source")), None))
        if preview_every and previews.ready and start_step == 1:
            previews.render(0)  # "before": the LoRA starts at zero, so this is the base model
    status.set(state="training", step=start_step - 1, max_steps=max_steps, message="training")
    t0 = time.time()
    transformer.train()
    step = start_step - 1
    for step in range(start_step, max_steps + 1):
        loss_acc = 0.0
        for _ in range(o.grad_accum):
            bucket = rng.choices(bucket_keys, weights=weights)[0]
            idx = [rng.choice(by_bucket[bucket]) for _ in range(o.micro_batch_size)]
            if kind != "sdxl":
                idx = _uniform_conditional_batch(idx, cache["latents"], by_bucket[bucket], rng)
            pairs = []
            for i in idx:
                cap = rng.choice(cache["captions"][i])
                if embeds_by_item is not None:
                    pairs.append(embeds_by_item[i][""] if rng.random() < settings.caption_dropout else embeds_by_item[i][cap])
                else:
                    pairs.append(empty if rng.random() < settings.caption_dropout else cache["embeds"][cap])
            prompt_embeds, prompt_mask = _pad_prompt_batch(pairs, device, dtype)
            x0 = torch.stack([
                cache["latents"][i]["mean"] + cache["latents"][i]["std"] * torch.randn_like(cache["latents"][i]["std"])
                for i in idx
            ]).to(device, dtype)
            x0 = (x0 - mean) * inv_std
            if kind == "sdxl":
                pooled = torch.stack([aux.to(device, dtype) for _, aux in pairs])
                timesteps = torch.randint(0, int(sched_cfg.get("num_train_timesteps", 1000)), (x0.shape[0],), device=device)
                time_ids = cache["time_ids"][bucket].expand(x0.shape[0], -1).to(device, dtype)
                loss = sdxl_loss(transformer, x0, prompt_embeds, pooled, time_ids, timesteps, sdxl_scheduler) / o.grad_accum
            else:
                source_x0 = None
                if all(cache["latents"][i].get("source_mean") is not None for i in idx):
                    source_x0 = torch.stack([
                        cache["latents"][i]["source_mean"] + cache["latents"][i]["source_std"] * torch.randn_like(cache["latents"][i]["source_std"])
                        for i in idx
                    ]).to(device, dtype)
                    source_x0 = (source_x0 - mean) * inv_std
                sigmas = sample_sigmas(settings.timestep_sampling, x0.shape[0], x0.shape[3] * x0.shape[4], sched_cfg).to(device, dtype)
                loss = flow_matching_loss(transformer, pipe_cls, x0, prompt_embeds, prompt_mask, sigmas, source_x0=source_x0, kind=kind) / o.grad_accum
            loss.backward()
            loss_acc += float(loss.detach())
        grad_norm = torch.nn.utils.clip_grad_norm_(params, o.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        running = loss_acc if step == start_step else 0.9 * running + 0.1 * loss_acc
        if not math.isfinite(loss_acc):
            raise RuntimeError("nan loss: the loss became NaN")
        if step % log_every == 0 or step == max_steps:
            elapsed = time.time() - t0
            status.log_metrics({"step": step, "loss": loss_acc, "learning_rate": scheduler.get_last_lr()[0], "grad_norm": float(grad_norm)})
            status.set(
                step=step, loss=round(running, 5), learning_rate=scheduler.get_last_lr()[0], grad_norm=float(grad_norm),
                eta_s=round(elapsed / step * (max_steps - step), 1), gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1024**3, 2),
                epoch=round(step * o.micro_batch_size * o.grad_accum / len(items), 2),
            )
        if step % save_every == 0 and step < max_steps:
            _save_image_checkpoint(
                pipe_cls, transformer, run_dir, step, optimizer, scheduler, get_peft_model_state_dict, kind,
                job, rng, running, config_hash, add_checkpoint_entry, version_for_checkpoint, get_current_version, set_current_version,
            )
            # with previews, each checkpoint has a picture of what it does: keep them (LoRA files are small)
            prune_checkpoints(run_dir, max(job.runtime.save_total_limit, 12) if preview_every else job.runtime.save_total_limit)
            status.set(last_checkpoint_step=step)
        if previews is not None and preview_every and step % preview_every == 0 and step < max_steps:
            previews.render(step)
        if stop_requested(run_dir):
            if step % save_every != 0 and step < max_steps:
                _save_image_checkpoint(
                    pipe_cls, transformer, run_dir, step, optimizer, scheduler, get_peft_model_state_dict, kind,
                    job, rng, running, config_hash, add_checkpoint_entry, version_for_checkpoint, get_current_version, set_current_version,
                )
                prune_checkpoints(run_dir, max(job.runtime.save_total_limit, 12) if preview_every else job.runtime.save_total_limit)
                status.set(last_checkpoint_step=step)
            break

    status.set(state="saving", message="saving the LoRA")
    _save_lora(pipe_cls, transformer, final_dir, get_peft_model_state_dict, kind)
    stopped = step < max_steps
    results: dict[str, Any] = {"metrics": {"train_loss": running, "steps": step}, "images": len(items), "stopped_early": stopped}
    final_rows = previews.render(step, final=True) if previews is not None and previews.ready else []
    if final_rows:
        results["samples"] = [{"prompt": r["prompt"], "path": r["path"]} for r in final_rows]
    del transformer, optimizer, scheduler, params, cache, mean, inv_std, empty, previews
    _release_memory()
    from brewery_ai.paths import atomic_write_text

    atomic_write_text(run_dir / "results.json", json.dumps(results, indent=1))
    if settings.sample_prompts and not final_rows:  # previews were unavailable: render with a fresh pipeline
        status.set(message="rendering sample images")
        try:
            rows = sample_images(run_dir, settings.sample_prompts[:4])
            results["samples"] = [{"prompt": r["prompt"], "path": r["finetuned"]} for r in rows]
            atomic_write_text(run_dir / "results.json", json.dumps(results, indent=1))
        except Exception as exc:  # samples are nice to have
            status.set(sample_error=str(exc)[:300])
    return {"metrics": results["metrics"], "stopped": stopped}


class Previews:
    """Sample images rendered *during* training with the model being trained.

    Reuses the in-memory transformer (with its LoRA) and the prompt embeddings cached before training, so only
    the small VAE is loaded: no second copy of the 20B model and no text encoder. The same seeds are used every
    time, so the sets show how the LoRA changes the same picture. Each set goes to ``samples/step_NNNNNN/`` and
    is listed in ``samples/index.json`` and in ``status.json`` (``samples``, ``last_sample_step``).
    A failure only switches previews off; training goes on.
    """

    def __init__(self, pipe_cls, info: Any, transformer, embeds: dict[str, Any], prompts: list[str], run_dir: Path, status: StatusWriter,
                 *, kind: str = "qwen_image_21", resolution: int, steps: int, device: str, dtype, seed: int = 1234, source_image: Path | None = None):
        self.transformer, self.embeds, self.prompts = transformer, embeds, prompts
        self.run_dir, self.status, self.kind = run_dir, status, kind
        self.source_image = source_image
        self.size = max(256, resolution // 32 * 32)
        self.steps, self.device, self.dtype, self.seed = steps, device, dtype, seed
        self.pipe: Any = None
        self.sets: list[dict[str, Any]] = []
        index_path = self.run_dir / "samples" / "index.json"
        if index_path.exists():
            try:
                previous = json.loads(index_path.read_text(encoding="utf-8")).get("sets", [])
                if isinstance(previous, list):
                    self.sets = [s for s in previous if isinstance(s, dict) and "step" in s and "dir" in s]
            except (OSError, json.JSONDecodeError):
                self.sets = []
        try:
            # the processor is just the tokenizer (tiny) but the pipeline needs it at start-up; only the big
            # text encoder is skipped, because the prompt embeddings were computed before training. SDXL's
            # two encoders are small and its __call__ needs the full component set, so they stay loaded.
            from brewery_ai.train import model as tmodel

            if kind == "sdxl":
                pipe = pipe_cls.from_pretrained(info.id, unet=transformer, torch_dtype=dtype, token=tmodel.hf_token())
            else:
                pipe = pipe_cls.from_pretrained(info.id, transformer=transformer, text_encoder=None, torch_dtype=dtype, token=tmodel.hf_token())
            pipe.vae.to(device)
            pipe.set_progress_bar_config(disable=True)
            self.pipe = pipe
        except Exception as exc:  # previews are a nicety
            self._fail(exc)

    @property
    def ready(self) -> bool:
        return self.pipe is not None and bool(self.prompts)

    def _fail(self, exc: Exception) -> None:
        self.pipe = None
        self.status.set(preview_error=f"{type(exc).__name__}: {exc}"[:300])

    def render(self, step: int, *, final: bool = False) -> list[dict[str, Any]]:
        if not self.ready:
            return []
        import torch

        rel = f"samples/step_{step:06d}"
        out_dir = self.run_dir / rel
        out_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, Any]] = []
        was_training = self.transformer.training
        self.transformer.eval()
        self.status.set(message=f"rendering {len(self.prompts)} preview image(s) at step {step}")
        try:
            for i, prompt in enumerate(self.prompts):
                pe, aux = self.embeds[prompt]
                call: dict[str, Any] = {
                    "prompt_embeds": pe.unsqueeze(0).to(self.device, self.dtype),
                    "height": self.size, "width": self.size, "num_inference_steps": self.steps,
                    "generator": torch.Generator("cpu").manual_seed(self.seed + i),
                }
                if self.kind == "sdxl":
                    call["pooled_prompt_embeds"] = aux.unsqueeze(0).to(self.device, self.dtype)
                else:
                    call["prompt_embeds_mask"] = None if aux is None else aux.unsqueeze(0).to(self.device)
                if self.kind == "qwen_image_edit" and self.source_image is not None:
                    from PIL import Image

                    with Image.open(self.source_image) as im:
                        call["image"] = im.convert("RGB").resize((self.size, self.size))
                image = self.pipe(**call).images[0]
                name = f"sample_{i:02d}.png"
                image.save(out_dir / name)
                row = {"prompt": prompt, "path": f"{rel}/{name}"}
                if final:  # the model card shows these
                    image.save(self.run_dir / "samples" / name)
                    row["path"] = f"samples/{name}"
                rows.append(row)
        except Exception as exc:
            self._fail(exc)
        finally:
            if was_training:
                self.transformer.train()
            _release_memory()
        if rows:
            self.sets = [s for s in self.sets if s["step"] != step] + [{"step": step, "dir": rel, "count": len(rows)}]
            index_path = self.run_dir / "samples" / "index.json"
            by_step = {int(s["step"]): s for s in self.sets if isinstance(s, dict) and "step" in s}
            if index_path.exists():
                try:
                    existing = json.loads(index_path.read_text(encoding="utf-8")).get("sets", [])
                    if isinstance(existing, list):
                        for s in existing:
                            if isinstance(s, dict) and "step" in s and "dir" in s:
                                by_step.setdefault(int(s["step"]), s)
                except (OSError, json.JSONDecodeError):
                    pass
            self.sets = [by_step[k] for k in sorted(by_step)]
            index = {"prompts": self.prompts, "sets": self.sets}
            index_path.write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
            self.status.set(samples=self.sets, last_sample_step=step, **({} if final else {"message": "training"}))
        return rows


def preview_prompts(settings: Any, captions: list[list[str]], limit: int = 4) -> list[str]:
    """The user's sample prompts, or a few training captions so there is always something to look at."""
    if settings.sample_prompts:
        return list(dict.fromkeys(settings.sample_prompts))[:limit]
    seen: list[str] = []
    for variants in captions:
        cap = (variants[0] if variants else "").strip()
        if cap and cap not in seen:
            seen.append(cap)
        if len(seen) >= min(limit, 3):
            break
    return seen


def _scheduler_config(model_id: str) -> str | None:
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(model_id, "scheduler/scheduler_config.json")
    except Exception:
        return None


def _save_lora(pipe_cls, transformer, out_dir: Path, get_state, kind: str = "qwen_image_21") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    state = get_state(transformer)
    layers_key = "unet_lora_layers" if kind == "sdxl" else "transformer_lora_layers"
    meta_key = "unet_lora_adapter_metadata" if kind == "sdxl" else "transformer_lora_adapter_metadata"
    kwargs: dict[str, Any] = {}
    try:
        kwargs[meta_key] = transformer.peft_config["default"].to_dict()
    except Exception:
        pass
    pipe_cls.save_lora_weights(save_directory=str(out_dir), **{layers_key: state}, **kwargs)


def _load_lora_weights(transformer: Any, checkpoint: Path, kind: str = "qwen_image_21") -> None:
    """Restore a diffusers LoRA checkpoint into the in-memory denoiser."""
    import torch
    from safetensors.torch import load_file

    safe = checkpoint / "pytorch_lora_weights.safetensors"
    binary = checkpoint / "pytorch_lora_weights.bin"
    if safe.is_file():
        state = load_file(str(safe))
    elif binary.is_file():
        state = torch.load(binary, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"image checkpoint has no LoRA weights: {checkpoint}")
    prefixes = ("transformer.", "unet.")
    stripped: dict[str, Any] = {}
    for key, value in state.items():
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        if key.endswith(".lora_A.weight") or key.endswith(".lora_B.weight"):
            # diffusers' save_lora_weights strips PEFT's adapter name; the in-memory
            # denoiser added the adapter under the default name.
            key = key[: -len(".weight")] + ".default.weight"
        stripped[key] = value
    if not stripped:
        raise ValueError(f"image checkpoint contains no LoRA tensors: {checkpoint}")
    result = transformer.load_state_dict(stripped, strict=False)
    matched = len(stripped) - len(result.unexpected_keys)
    if matched <= 0:
        raise ValueError(f"image checkpoint LoRA keys do not match the denoiser: {checkpoint}")


def _save_image_checkpoint(
    pipe_cls: Any,
    transformer: Any,
    run_dir: Path,
    step: int,
    optimizer: Any,
    scheduler: Any,
    get_state: Any,
    kind: str,
    job: TrainJob,
    rng: random.Random,
    running: float,
    config_hash: str,
    add_entry: Any,
    version_for_checkpoint: Any,
    get_current: Any,
    set_current: Any,
) -> None:
    """Atomically save LoRA weights plus exact optimizer/scheduler/RNG state."""
    import shutil

    from brewery_ai.train.checkpoint import _fsync_directory, _fsync_tree, save_training_state

    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final = ckpt_dir / f"checkpoint-{step}"
    tmp = ckpt_dir / f".checkpoint-{step}.tmp"
    backup = ckpt_dir / f".checkpoint-{step}.bak"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(backup, ignore_errors=True)
    tmp.mkdir(parents=True)
    _save_lora(pipe_cls, transformer, tmp, get_state, kind)
    save_training_state(tmp, optimizer, scheduler)
    version_id = version_for_checkpoint(run_dir, job.family, job.base_model, final.name)
    state = {
        "global_step": int(step),
        "config_hash": config_hash,
        "running_loss": float(running),
        "rng_state": _rng_state_to_json(rng.getstate()),
        "version_id": version_id,
    }
    (tmp / "trainer_state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
    _fsync_tree(tmp)
    if final.exists():
        final.rename(backup)
    tmp.rename(final)
    _fsync_directory(ckpt_dir)
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
    add_entry(run_dir, version_id, step, status="running", checkpoint=final.name, config_hash=config_hash)
    if get_current(run_dir) is None:
        set_current(run_dir, version_id)


def _prune_checkpoints(ckpt_dir: Path, keep: int, run_dir: Path | None = None) -> None:
    if run_dir is not None:
        from brewery_ai.train.checkpoint import prune_checkpoints

        prune_checkpoints(run_dir, keep)
        return
    import shutil

    ckpts = sorted(ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    for old in ckpts[:-keep] if keep > 0 else []:
        shutil.rmtree(old, ignore_errors=True)


# --------------------------------------------------------------------------- #
# sampling
# --------------------------------------------------------------------------- #


def sample_images(run_dir: Path, prompts: list[Any], compare_base: bool = False, steps: int | None = None, prefix: str = "sample") -> list[dict[str, Any]]:
    """Render ``prompts`` with the trained LoRA into ``samples/<prefix>_NN.png`` (training samples use
    "sample", test_model uses "test" so the model card's samples are never overwritten)."""
    import torch

    job = TrainJob.load(run_dir / "job.yaml")
    info = job.resolved_model()
    pipe_cls, _ = _import_diffusers(info.profile.pipeline.get("kind", "qwen_image_21"))
    from brewery_ai.train import model as tmodel

    pipe = pipe_cls.from_pretrained(info.id, torch_dtype=torch.bfloat16, token=tmodel.hf_token())
    pipe.load_lora_weights(str(run_dir / "final"), adapter_name="brew")
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3 if torch.cuda.is_available() else 0
    if total_gb >= 48:
        pipe.to("cuda")
    else:
        pipe.enable_model_cpu_offload()
    res = job.image.resolution if job.image else 1024
    out_dir = run_dir / "samples"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for i, prompt in enumerate(prompts):
        text = str(prompt)
        gen = torch.Generator("cpu").manual_seed(1234 + i)
        kwargs = dict(prompt=text, height=res, width=res, num_inference_steps=steps or (job.image.sample_steps if job.image else 30), generator=gen)
        image = pipe(**kwargs).images[0]
        name = f"{prefix}_{i:02d}.png"
        image.save(out_dir / name)
        row = {"prompt": text, "finetuned": f"samples/{name}"}
        if compare_base:
            pipe.disable_lora()
            base = pipe(**{**kwargs, "generator": torch.Generator("cpu").manual_seed(1234 + i)}).images[0]
            base_name = f"{prefix}_base_{i:02d}.png"
            base.save(out_dir / base_name)
            row["base"] = f"samples/{base_name}"
            pipe.enable_lora()
        rows.append(row)
    return rows
