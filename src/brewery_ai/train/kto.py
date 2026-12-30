"""KTO training (worker side).

The loss is :func:`brewery_ai.train.rl_losses.kto_loss` (unit-tested); this module wraps it in
an HF ``Trainer`` over KTO samples (single labelled answers + precomputed reference log-probs),
mirroring :mod:`brewery_ai.train.dpo`. Training execution is exercised by the ``slow`` CI smoke
test (``tests/test_train_cpu.py``), not here.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch

from brewery_ai.etf.render import IGNORE_INDEX
from brewery_ai.train.dpo import selective_logprobs
from brewery_ai.train.rl_losses import kto_loss


def kto_sequence_logps(model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Sum of log-probs over each sequence's supervised (completion) tokens."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1, :]
    targets = labels[:, 1:]
    mask = targets != IGNORE_INDEX
    return (selective_logprobs(logits, targets) * mask).sum(-1)


@torch.no_grad()
def precompute_kto_reference(model: Any, dataset: Any, collator: Any, batch_size: int, status: Any | None = None) -> list[float]:
    """Reference log-probs per KTO sample, computed once with the untrained starting model."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    out: list[float] = []
    for start in range(0, len(dataset), batch_size):
        feats = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        batch = collator(feats)
        logps = kto_sequence_logps(model, batch["input_ids"].to(device), batch["attention_mask"].to(device), batch["labels"].to(device))
        out.extend(float(x) for x in logps.tolist())
        if status is not None and (start // batch_size) % 10 == 0:
            status.set(message=f"computing reference scores {min(start + batch_size, len(dataset))}/{len(dataset)}")
    if was_training:
        model.train()
    return out


def make_kto_trainer_class():
    from brewery_ai.train.compile_safe import make_compile_safe_trainer_class

    class KTOTrainer(make_compile_safe_trainer_class()):
        """HF Trainer with the KTO objective and good/bad reward metrics in the logs."""

        def __init__(self, *args, beta: float = 0.1, **kwargs):
            super().__init__(*args, **kwargs)
            self.beta = beta
            self.model_accepts_loss_kwargs = False
            self._metrics: dict[str, list[float]] = defaultdict(list)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            policy = kto_sequence_logps(model, inputs["input_ids"], inputs["attention_mask"], inputs["labels"])
            ref = inputs["ref_logps"].to(policy.dtype)
            labels = inputs["kto_labels"]
            loss, rewards = kto_loss(policy, ref, labels, self.beta)
            prefix = "eval_" if not model.training else ""
            good, bad = labels > 0.5, labels < 0.5
            self._metrics[prefix + "rewards/good"].append(rewards[good].mean().item() if bool(good.any()) else 0.0)
            self._metrics[prefix + "rewards/bad"].append(rewards[bad].mean().item() if bool(bad.any()) else 0.0)
            return (loss, {"logits": policy}) if return_outputs else loss

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            inputs = self._prepare_inputs(inputs)
            with torch.no_grad():
                loss = self.compute_loss(model, inputs)
            return loss.detach(), None, None

        def log(self, logs: dict[str, float], *args, **kwargs) -> None:
            eval_mode = any(k.startswith("eval_") for k in logs)
            for key in list(self._metrics):
                if key.startswith("eval_") == eval_mode and self._metrics[key]:
                    vals = self._metrics.pop(key)
                    logs[key] = round(sum(vals) / len(vals), 5)
            super().log(logs, *args, **kwargs)

    return KTOTrainer