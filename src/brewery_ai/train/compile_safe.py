"""Saving an adapter from a possibly-compiled model, safely.

``torch.compile`` wraps the model in an ``OptimizedModule``, which is neither a
``PreTrainedModel`` nor a ``PeftModel``. HF Trainer therefore falls back to
``self.model.state_dict()`` (every key prefixed ``_orig_mod.``) and hands that to peft's
``save_pretrained``, whose key filter recognises none of them and writes an adapter with
zero tensors. Nothing warns: the next stage simply trains from the base model.

This lives in its own module because every objective trainer needs it, and ``runner``
imports the objective modules lazily, so they cannot import the class back out of it.
"""

from __future__ import annotations

from pathlib import Path

# A safetensors file holding no tensors is a bare header of about 40 bytes.
EMPTY_ADAPTER_MAX_BYTES = 64


def adapter_is_empty(path: Path) -> bool:
    """True when an adapter file exists but holds no tensors.

    A safetensors file with nothing in it is a bare header of about 40 bytes. Nothing
    downstream complains about one: the next stage just trains from the base model.
    """
    return path.exists() and path.stat().st_size <= EMPTY_ADAPTER_MAX_BYTES


_CACHED: type | None = None


def make_compile_safe_trainer_class() -> type:
    """The ``Trainer`` subclass that saves a usable adapter from a compiled model.

    A factory rather than a module-level class so importing this module does not drag in
    transformers; the callers already import it lazily. The result is cached so every
    objective shares one class identity (``issubclass`` works, and so does isinstance).
    """
    global _CACHED
    if _CACHED is not None:
        return _CACHED
    from transformers import Trainer

    class CompileSafeTrainer(Trainer):
        """Strips the ``_orig_mod.`` prefix on save and refuses to persist an empty adapter."""

        def _track_num_input_tokens(self, inputs):
            # NoPadMaskCollator sets attention_mask to None on an all-ones batch so a compiled
            # forward takes its no-mask fast path; the stock non-padding counter then does
            # inputs["attention_mask"].sum() and crashes on None. An all-ones batch has no
            # padding, so every token in it is real: hand the counter an all-ones mask.
            track = getattr(super(), "_track_num_input_tokens", None)
            if track is None:
                return None
            if hasattr(inputs, "get") and inputs.get("attention_mask", 1) is None and "input_ids" in inputs:
                import torch
                inputs = {**inputs, "attention_mask": torch.ones_like(inputs["input_ids"])}
            return track(inputs)

        def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
            # A compiled module carries its parameters under _orig_mod., so the stock loader
            # matches nothing and warns about every key; load into the unwrapped model instead.
            target = self.model if model is None else model
            inner = getattr(target, "_orig_mod", None)
            if inner is not None:
                return super()._load_from_checkpoint(resume_from_checkpoint, inner)
            return super()._load_from_checkpoint(resume_from_checkpoint, model)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if getattr(self, "_offload_saved", False):
                from brewery_ai.train.memory import saved_tensor_offload

                with saved_tensor_offload():
                    return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)

        def create_optimizer(self, model=None):
            opt = super().create_optimizer(model)
            ratio = getattr(self, "_loraplus_lr_ratio", None)
            if opt is not None and ratio and ratio != 1.0:
                from brewery_ai.train.model import loraplus_param_groups

                opt = loraplus_param_groups(self.model, opt, ratio)
            return opt

        def _save(self, output_dir=None, state_dict=None):
            if state_dict is None:
                state_dict = self.model.state_dict()
            state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
            result = super()._save(output_dir, state_dict=state_dict)
            # An empty adapter is indistinguishable from a good one by filename, and nothing
            # downstream complains: the next stage just trains from the base model.
            if output_dir is not None:
                safe = Path(output_dir) / "adapter_model.safetensors"
                if adapter_is_empty(safe):
                    raise RuntimeError(f"saved an empty adapter to {safe} ({safe.stat().st_size} bytes)")
            return result

    _CACHED = CompileSafeTrainer
    return _CACHED
