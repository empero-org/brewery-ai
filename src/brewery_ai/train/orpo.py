"""ORPO training (worker side): reference-free SFT + preference in one stage.

The loss is :func:`brewery_ai.train.rl_losses.orpo_loss` (unit-tested). ORPO uses the same
chosen/rejected pairs and collator as DPO but needs **no reference model**, which is its point.
Training execution is exercised by the ``slow`` CI smoke test, not here.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch

from brewery_ai.etf.render import IGNORE_INDEX
from brewery_ai.train.dpo import selective_logprobs
from brewery_ai.train.rl_losses import orpo_loss


def pair_logps(model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum of log-probs over each sequence's supervised tokens, and the token counts."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1, :]
    targets = labels[:, 1:]
    mask = targets != IGNORE_INDEX
    logps = selective_logprobs(logits, targets) * mask
    return logps.sum(-1), mask.sum(-1)


def make_orpo_trainer_class():
    from brewery_ai.train.compile_safe import make_compile_safe_trainer_class

    class ORPOTrainer(make_compile_safe_trainer_class()):
        """HF Trainer with the ORPO objective (NLL on chosen + preference margin, no reference)."""

        def __init__(self, *args, alpha: float = 0.1, **kwargs):
            super().__init__(*args, **kwargs)
            self.alpha = alpha
            self.model_accepts_loss_kwargs = False
            self._metrics: dict[str, list[float]] = defaultdict(list)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            logps, ntok = pair_logps(model, inputs["input_ids"], inputs["attention_mask"], inputs["labels"])
            b = inputs["input_ids"].shape[0] // 2  # the collator stacks chosen then rejected
            loss, terms = orpo_loss(logps[:b], logps[b:], ntok[:b], ntok[b:], self.alpha)
            prefix = "eval_" if not model.training else ""
            self._metrics[prefix + "loss/nll"].append(terms["nll"].item())
            self._metrics[prefix + "loss/orpo"].append(terms["orpo"].item())
            return (loss, {"logits": logps}) if return_outputs else loss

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

    return ORPOTrainer