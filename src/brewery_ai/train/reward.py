"""Reward-model training (worker side): a scalar value head on the base, ranked with Bradley-Terry.

The ranking loss is :func:`brewery_ai.train.rl_losses.bradley_terry_loss` (unit-tested). A reward
model scores a whole response with ``head(mean-pooled last hidden state)``; chosen/rejected pairs
are trained so the chosen scores higher. The head is a small ``nn.Module`` trained jointly with the
LoRA/weights adapter. Training execution is exercised by the ``slow`` CI smoke test, not here.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
import torch.nn as nn

from brewery_ai.train.rl_losses import bradley_terry_loss


class MeanPoolHead(nn.Module):
    """``hidden_size -> 1`` scalar reward from the mean-pooled last hidden state."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1)

    def forward(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # The backbone may run in bf16 while the scalar head stays fp32 (and vice versa); align the
        # hidden states to the head's own parameters so the projection never sees a dtype/device mix.
        w = self.proj.weight
        last_hidden_state = last_hidden_state.to(device=w.device, dtype=w.dtype)
        mask = attention_mask.to(device=w.device, dtype=w.dtype).unsqueeze(-1)
        pooled = (last_hidden_state * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
        return self.proj(pooled).squeeze(-1)


def reward_from_hidden(head: MeanPoolHead, model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Scalar reward per sequence from the base model's last hidden state + the value head."""
    # Unwrap to the transformer backbone (the module whose output has .last_hidden_state):
    # peft: PeftModel.base_model -> LoraModel.model -> CausalLM.model -> backbone;
    # plain causal LM: .model -> backbone; a bare encoder model is already its own backbone.
    backbone = model
    wrapped = getattr(backbone, "base_model", None)
    if wrapped is not None:
        backbone = getattr(wrapped, "model", backbone)
    backbone = getattr(backbone, "model", backbone)
    hidden = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    return head(hidden, attention_mask)


def make_reward_trainer_class(head: MeanPoolHead):
    from brewery_ai.train.compile_safe import make_compile_safe_trainer_class

    class RewardTrainer(make_compile_safe_trainer_class()):  # type: ignore[misc]
        """HF Trainer that ranks chosen above rejected with the Bradley-Terry loss."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = False
            self._metrics: dict[str, list[float]] = defaultdict(list)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            ids, mask = inputs["input_ids"], inputs["attention_mask"]
            rewards = reward_from_hidden(head, model, ids, mask)
            b = ids.shape[0] // 2  # the collator stacks chosen then rejected
            chosen, rejected = rewards[:b], rewards[b:]
            loss, accuracy = bradley_terry_loss(chosen, rejected)
            prefix = "eval_" if not model.training else ""
            self._metrics[prefix + "rewards/accuracy"].append(accuracy.item())
            self._metrics[prefix + "rewards/margin"].append((chosen - rejected).mean().detach().item())
            return (loss, {"logits": rewards}) if return_outputs else loss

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

    return RewardTrainer