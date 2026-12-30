"""GRPO training core (worker side): group-relative policy optimization with verifiable rewards.

This module is the *loss/advantage* core, wiring the unit-tested pieces -
:func:`~brewery_ai.train.rl_losses.grpo_advantage`, :func:`~brewery_ai.train.rl_losses.policy_gradient_loss`
and the reward :mod:`~brewery_ai.verifiers` - into one step. The sample -> verify -> update loop
needs the live model (``model.generate`` for the rollouts), so it lives in the runner; it is
exercised by the ``slow`` CI smoke test, not here. Keeping the math here means it is testable
without a GPU (``tests/test_rl_losses.py``) and the loop is a thin driver.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from brewery_ai.train.rl_losses import dr_grpo_advantage, grpo_advantage, policy_gradient_loss

log = logging.getLogger("brewery.grpo")


def group_spread(rewards: torch.Tensor) -> float:
    """How much the rewards inside one group differ (max - min).

    A group whose rewards are all equal carries no relative signal: the
    group-relative advantage is exactly zero and the update does nothing. The
    spread is what tells a working run from a dead one.
    """
    if rewards.numel() == 0:
        return 0.0
    return float(rewards.max() - rewards.min())


def summarize_spread(rows: list[dict[str, Any]], spreads: list[float]) -> dict[str, Any]:
    """Say whether the run had any learning signal at all.

    Every GB10 GRPO run on this box had a constant reward in every group, so every
    advantage was zero and the run "completed" without having learned anything. A
    dead run has to be *reported* as dead, not filed under "completed".
    """
    total = len(spreads)
    varied = sum(1 for s in spreads if s > 0)
    if total == 0:
        dead = True
        reason = "no GRPO groups completed, so there was no reward spread or group-relative learning signal"
    elif varied == 0:
        dead = True
        reason = (
            "every group had the same reward, so the group-relative advantage was zero everywhere "
            "and the policy did not change: the reward is not discriminating between the rollouts "
            "(a verifier that always passes, a reward function that is constant, or a task the model "
            "never solves in any rollout)"
        )
    else:
        dead = False
        reason = ""
    return {
        "dead": dead,
        "groups": total,
        "groups_with_spread": varied,
        "reason": reason,
    }


def _without_adapter(model: Any) -> Any:
    """The base model behind a LoRA adapter - the policy before this run's updates.

    PEFT's ``disable_adapter`` turns the adapter off for the forward pass, so the base
    model *is* the reference policy. That is what makes the KL guard affordable: a second
    copy of a 32B model does not fit next to the training one.
    """
    disable = getattr(model, "disable_adapter", None)
    if callable(disable):
        return disable()
    return contextlib.nullcontext()


def grpo_reference(model: Any, job: Any, status: Any | None = None) -> tuple[Any | None, bool]:
    """The frozen reference policy for GRPO's KL guard (``kl_beta``).

    For a LoRA run the reference is the **base model behind the adapter**: with the
    adapter switched off the model *is* the starting policy, so the guard costs no
    extra memory (a second copy of a 32B model does not fit next to the training one
    on a 121 GB box).

    For a full fine-tune there is no adapter to switch off, so the reference would
    have to be a second copy of the weights. That is not affordable for a large model,
    so the guard is reported as inactive rather than quietly measuring zero.

    Returns ``(ref_model, ref_is_base)``.
    """
    beta = float(getattr(getattr(job, "grpo", None), "kl_beta", 0.0) or 0.0)
    if beta <= 0:
        return None, False
    method = str(getattr(job, "method", "") or "")
    if method in ("lora", "qlora") and callable(getattr(model, "disable_adapter", None)):
        return model, True
    if method in ("lora", "qlora"):
        log.warning("kl_beta is set but this model has no adapter to disable: the KL guard is inactive")
        if status is not None:
            status.set(message="the KL guard is inactive: this LoRA model cannot disable its adapter")
        return None, False
    # Never deepcopy a full model here: for a large fine-tune that is another full
    # GPU allocation and can OOM before training starts. Callers can pass an explicit
    # frozen ref_model to grpo_train when they have enough memory for one.
    log.warning("kl_beta is set for a full fine-tune, but no frozen reference was supplied: the KL guard is inactive")
    if status is not None:
        status.set(message="the KL guard is inactive: full-model training needs an explicit frozen reference model")
    return None, False


def grpo_policy_loss(policy_logps: torch.Tensor, ref_logps: torch.Tensor | None, rewards: torch.Tensor, rollouts: int, kl_beta: float = 0.0, loss_type: str = "grpo") -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """One GRPO update's loss over ``N = n_prompts * rollouts`` sampled completions.

    ``policy_logps`` / ``ref_logps`` are per-completion summed log-probs (``ref_logps`` may be
    None); ``rewards`` are the verifier/reward scores; ``rollouts`` is the group size. Returns
    ``(loss, {"advantage_mean", "kl"})`` - the advantage is group-relative, the KL keeps the
    policy from drifting off the reference (reward-hacking guard).
    """
    if rollouts <= 0:
        raise ValueError(f"the group size must be positive, got {rollouts}")
    if rewards.numel() % rollouts != 0:
        # Silently reshaping to (-1, group_size) would drop the leftovers and pair rewards
        # with the wrong completions, so the group structure has to line up.
        raise ValueError(f"{rewards.numel()} rewards do not split into groups of {rollouts}")
    if loss_type == "dr_grpo":
        advantages = dr_grpo_advantage(rewards, rollouts)
    else:
        advantages = grpo_advantage(rewards, rollouts)
    if loss_type == "dapo":
        # DAPO dynamic sampling: a group whose rewards are all equal carries no learning signal
        r = rewards.float().reshape(-1, rollouts)
        keep = (r.max(dim=1).values - r.min(dim=1).values).gt(0).repeat_interleave(rollouts)
        if not bool(keep.any()):
            # A zero loss without a grad_fn makes loss.backward() raise; keep the graph so a
            # uniform-reward group is a no-op update instead of a crash.
            zero = policy_logps.sum() * 0.0
            return zero, {"advantage_mean": torch.zeros(()), "kl": torch.zeros(()), "kept_groups": torch.zeros(())}
        kept_ref = None if ref_logps is None else ref_logps[keep]
        loss = policy_gradient_loss(policy_logps[keep], advantages[keep], ref_logprobs=kept_ref, beta=kl_beta)
        kl = (policy_logps[keep] - kept_ref).mean().detach() if kept_ref is not None else torch.zeros(())
        return loss, {"advantage_mean": advantages[keep].mean().detach(), "kl": kl.detach(), "kept_groups": torch.tensor(int(keep.sum().item()) // rollouts)}
    loss = policy_gradient_loss(policy_logps, advantages, ref_logprobs=ref_logps, beta=kl_beta)
    kl = (policy_logps - ref_logps).mean().detach() if ref_logps is not None else torch.zeros(())
    return loss, {"advantage_mean": advantages.mean().detach(), "kl": kl.detach()}


def score_rollouts(
    prompts: list[str],
    completions: list[str],
    verifier: Any | None,
    reward_fn: Callable[[str, str], float] | None = None,
) -> torch.Tensor:
    """Score each ``(prompt, completion)`` rollout with a verifier or a reward callable -> [N] rewards.

    Used by the runner's GRPO loop after generation. ``verifier`` is a
    :class:`~brewery_ai.verifiers.Verifier`; ``reward_fn`` a ``fn(prompt, completion) -> float``
    (e.g. a reward model's head). At least one is required.
    """
    if verifier is None and reward_fn is None:
        raise ValueError("GRPO needs a verifier or a reward function to score rollouts")
    rewards = []
    for prompt, completion in zip(prompts, completions, strict=True):
        if verifier is not None:
            rewards.append(float(verifier.verify(prompt, completion)))
        else:
            assert reward_fn is not None
            rewards.append(float(reward_fn(prompt, completion)))
    return torch.tensor(rewards, dtype=torch.float32)


def _save_grpo_checkpoint(
    model: Any,
    tok: Any,
    run_dir: Path,
    step: int,
    *,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    sampler: dict[str, Any] | None = None,
    prompt_sha256: str | None = None,
    rollouts: int | None = None,
    run_config: dict[str, Any] | None = None,
    version_profile: str | None = None,
    version_base: str | None = None,
) -> None:
    """Atomically save weights and all state needed to continue the custom loop."""
    from brewery_ai.train.checkpoint import config_fingerprint, save_custom_checkpoint

    save_custom_checkpoint(
        model, tok, run_dir, step, optimizer=optimizer, scheduler=scheduler,
        sampler=sampler, prompt_sha256=prompt_sha256, rollouts=rollouts,
        extra_state={"run_config": run_config},
        version_profile=version_profile, version_base=version_base,
        config_hash=config_fingerprint(run_config) if run_config is not None else None,
    )


def _prune_grpo_checkpoints(run_dir: Path, limit: int | None) -> None:
    """Keep the newest ``limit`` checkpoints while protecting ledger current/released versions."""
    from brewery_ai.train.checkpoint import prune_checkpoints

    prune_checkpoints(run_dir, limit)


def _planned_grpo_steps(prompt_ids: list[list[int]], *, rollouts: int, epochs: float, max_samples: int, max_steps: int | None) -> int:
    """Number of updates this loop can perform, used for scheduler and default saves."""
    planned = len(prompt_ids) * max(1, math.ceil(float(epochs)))
    planned = min(planned, max(1, math.ceil(max_samples / max(1, rollouts))))
    if max_steps is not None:
        planned = min(planned, max_steps)
    return max(1, planned)


def _default_save_every(planned_steps: int) -> int:
    """Match the standard Trainer cadence: at least 25 steps, otherwise a quarter run."""
    return max(25, planned_steps // 4)


def _prompt_signature(prompt_ids: list[list[int]]) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(prompt_ids, separators=(",", ":")).encode("utf-8")).hexdigest()


def grpo_train(
    model: Any,
    tok: Any,
    prompt_ids: list[list[int]],
    verifier: Any,
    *,
    rollouts: int = 4,
    kl_beta: float = 0.0,
    max_samples: int = 10000,
    max_steps: int | None = None,
    lr: float = 1e-5,
    epochs: float = 1,
    max_new_tokens: int = 256,
    temperature: float = 0.9,
    ref_model: Any | None = None,
    ref_is_base: bool = False,
    status: Any | None = None,
    rollout_log: Path | None = None,
    loss_type: str = "grpo",
    should_stop: Callable[[], bool] | None = None,
    save_steps: int | None = None,
    save_total_limit: int | None = 2,
    run_dir: Path | None = None,
    start_step: int = 0,
    resume_checkpoint: str | Path | None = None,
    scheduler_name: str = "constant",
    warmup_ratio: float = 0.0,
    weight_decay: float = 0.0,
    max_grad_norm: float = 1.0,
    seed: int = 42,
    version_profile: str | None = None,
    version_base: str | None = None,
) -> dict[str, Any]:
    """Run on-policy GRPO with resumable, bounded checkpoints.

    Each prompt produces one group and one optimizer update. A checkpoint contains
    the model, optimizer, scheduler, RNG, explicit epoch/prompt cursor, and a
    fingerprint of the run configuration; incompatible resumes are rejected.
    """
    import random

    import torch
    from torch.optim import AdamW
    from transformers import get_scheduler

    from brewery_ai.etf.render import IGNORE_INDEX
    from brewery_ai.train.checkpoint import checkpoint_complete, load_model_checkpoint, load_training_state
    from brewery_ai.train.dpo import sequence_logps

    if rollouts <= 0:
        raise ValueError("GRPO rollouts must be positive")
    prompt_sha256 = _prompt_signature(prompt_ids)
    planned = _planned_grpo_steps(prompt_ids, rollouts=rollouts, epochs=epochs, max_samples=max_samples, max_steps=max_steps)
    max_epochs = max(1, math.ceil(float(epochs)))
    run_config = {
        "prompt_sha256": prompt_sha256,
        "prompt_count": len(prompt_ids),
        "rollouts": int(rollouts),
        "epochs": float(epochs),
        "max_samples": int(max_samples),
        "max_steps": max_steps,
        "planned_steps": planned,
        "lr": float(lr),
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "loss_type": loss_type,
        "kl_beta": float(kl_beta),
        "ref_is_base": bool(ref_is_base),
        "has_ref_model": ref_model is not None,
        "scheduler_name": scheduler_name,
        "warmup_ratio": float(warmup_ratio),
        "weight_decay": float(weight_decay),
        "max_grad_norm": float(max_grad_norm),
    }
    resume_path = Path(resume_checkpoint) if resume_checkpoint is not None else None
    resume_state: dict[str, Any] = {}
    start_epoch = 0
    start_prompt_index = 0
    produced = 0
    if resume_path is not None:
        if not checkpoint_complete(resume_path, require_training_state=True):
            raise FileNotFoundError(f"GRPO checkpoint is incomplete or lacks exact-resume state: {resume_path}")
        resume_state = json.loads((resume_path / "trainer_state.json").read_text(encoding="utf-8"))
        saved_step = int(resume_state["global_step"])
        if start_step and saved_step != int(start_step):
            raise ValueError(f"resume step mismatch: requested {start_step}, checkpoint has {saved_step}")
        start_step = saved_step
        if resume_state.get("rollouts") not in (None, rollouts):
            raise ValueError("cannot resume GRPO with a different rollout group size")
        signature = resume_state.get("prompt_sha256")
        sampler_state = resume_state.get("sampler")
        if not signature or not isinstance(sampler_state, dict) or "produced" not in sampler_state:
            raise ValueError("GRPO checkpoint lacks the exact prompt cursor; refusing an approximate resume")
        if signature != prompt_sha256:
            raise ValueError("cannot resume GRPO with a different prompt order")
        saved_config = resume_state.get("run_config")
        if not isinstance(saved_config, dict) or saved_config != run_config:
            raise ValueError("cannot resume GRPO with a different run configuration")
        produced = int(sampler_state["produced"])
        if produced < 0 or produced % rollouts != 0 or start_step != produced // rollouts:
            raise ValueError("GRPO checkpoint has inconsistent sample/step state")
        cursor = sampler_state.get("cursor")
        if not isinstance(cursor, dict) or "epoch" not in cursor or "prompt_index" not in cursor:
            raise ValueError("GRPO checkpoint lacks the exact epoch/prompt cursor")
        raw_epoch, raw_prompt = cursor["epoch"], cursor["prompt_index"]
        if (isinstance(raw_epoch, bool) or not isinstance(raw_epoch, int)
                or isinstance(raw_prompt, bool) or not isinstance(raw_prompt, int)):
            raise ValueError("GRPO checkpoint cursor must contain integer epoch and prompt_index")
        start_epoch, start_prompt_index = raw_epoch, raw_prompt
        if start_epoch < 0 or start_epoch > max_epochs or start_prompt_index < 0:
            raise ValueError("GRPO checkpoint cursor is outside the run plan")
        if prompt_ids and start_prompt_index >= len(prompt_ids):
            raise ValueError("GRPO checkpoint prompt_index is outside the prompt list")
        if not prompt_ids and start_prompt_index != 0:
            raise ValueError("GRPO checkpoint prompt_index is invalid for an empty prompt list")
        if start_epoch == max_epochs and start_prompt_index != 0:
            raise ValueError("GRPO checkpoint cursor is past the final epoch")
        load_model_checkpoint(model, resume_path)
    elif int(start_step) > 0:
        raise ValueError("start_step requires resume_checkpoint so optimizer and sampler state are restored")

    if resume_path is None:
        torch.manual_seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    device = next(model.parameters()).device
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("GRPO needs at least one trainable parameter")
    opt = AdamW(parameters, lr=lr, weight_decay=weight_decay)
    warmup_steps = int(math.ceil(planned * max(0.0, float(warmup_ratio))))
    scheduler = get_scheduler(
        scheduler_name,
        opt,
        num_warmup_steps=warmup_steps,
        num_training_steps=planned,
    )
    if resume_path is not None:
        load_training_state(resume_path, opt, scheduler)

    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    save_every = save_steps if save_steps is not None else _default_save_every(planned)

    def _logps(m: Any, ids_prompt: list[int], ids_completion: list[int]) -> torch.Tensor:
        full = ids_prompt + ids_completion
        labels = [IGNORE_INDEX] * len(ids_prompt) + ids_completion
        iid = torch.tensor([full], device=device)
        amask = torch.ones_like(iid)
        lab = torch.tensor([labels], device=device)
        lp, _n = sequence_logps(m, iid, amask, lab)
        return lp[0]

    initial_mode = model.training
    log_fh = open(rollout_log, "a" if resume_path is not None or start_step else "w", encoding="utf-8") if rollout_log else None
    step_metrics: list[dict[str, Any]] = []
    spreads: list[float] = []
    stopped = False
    done = start_step
    last_saved_step = start_step
    next_cursor = {"epoch": start_epoch, "prompt_index": start_prompt_index}
    try:
        for epoch_index in range(max_epochs):
            if stopped:
                break
            for prompt_index, pid in enumerate(prompt_ids):
                if epoch_index < start_epoch:
                    continue
                if epoch_index == start_epoch and prompt_index < start_prompt_index:
                    continue
                done = produced // rollouts
                if produced >= max_samples or (max_steps is not None and done >= max_steps):
                    break
                if should_stop is not None and should_stop():
                    stopped = True
                    break
                pid = list(pid)
                was_training = model.training
                model.eval()
                try:
                    with torch.no_grad():
                        inp = torch.tensor([pid], device=device)
                        gen = model.generate(
                            inp, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                            temperature=max(temperature, 1e-5), num_return_sequences=rollouts,
                            pad_token_id=pad, eos_token_id=eos,
                        )
                finally:
                    model.train(was_training)
                prompt_text = tok.decode(pid, skip_special_tokens=True)
                completions, comp_ids = [], []
                for g in gen:
                    comp = [int(t) for t in g[len(pid):].tolist()]
                    comp_ids.append(comp)
                    completions.append(tok.decode(comp, skip_special_tokens=True))
                rewards = score_rollouts([prompt_text] * rollouts, completions, verifier).to(device)
                if not bool(torch.isfinite(rewards).all()):
                    raise FloatingPointError("GRPO received a NaN or infinite reward")
                if log_fh is not None:
                    step_no = produced // rollouts + 1
                    for _c, _r in zip(completions, rewards.tolist(), strict=True):
                        log_fh.write(json.dumps({"step": step_no, "prompt": prompt_text, "completion": _c, "reward": _r}) + "\n")
                policy_logps = torch.stack([_logps(model, pid, c) for c in comp_ids])
                if not bool(torch.isfinite(policy_logps).all()):
                    raise FloatingPointError("GRPO policy log-probabilities became NaN or infinite")
                ref_logps = None
                if ref_model is not None and kl_beta:
                    ref_was_training = ref_model.training
                    ref_model.eval()
                    try:
                        with torch.no_grad():
                            if ref_is_base:
                                with _without_adapter(ref_model):
                                    ref_logps = torch.stack([_logps(ref_model, pid, c) for c in comp_ids])
                            else:
                                ref_logps = torch.stack([_logps(ref_model, pid, c) for c in comp_ids])
                        if not bool(torch.isfinite(ref_logps).all()):
                            raise FloatingPointError("GRPO reference log-probabilities became NaN or infinite")
                    finally:
                        ref_model.train(ref_was_training)
                loss, m = grpo_policy_loss(policy_logps, ref_logps, rewards, rollouts, kl_beta, loss_type)
                if not bool(torch.isfinite(loss.detach())):
                    raise FloatingPointError("GRPO loss became NaN or infinite")
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
                opt.step()
                scheduler.step()
                produced += rollouts
                spread = group_spread(rewards)
                spreads.append(spread)
                done = produced // rollouts
                next_epoch = epoch_index
                next_prompt = prompt_index + 1
                if next_prompt >= len(prompt_ids):
                    next_epoch += 1
                    next_prompt = 0
                next_cursor = {"epoch": next_epoch, "prompt_index": next_prompt}
                row = {"step": done, **{k: (round(float(v), 5) if torch.is_tensor(v) else v) for k, v in m.items()}}
                row["reward_mean"] = round(float(rewards.mean()), 5)
                row["reward_spread"] = round(spread, 5)
                row["loss"] = round(float(loss.detach()), 5)
                row["kl_active"] = bool(kl_beta and ref_model is not None)
                step_metrics.append(row)
                if status is not None:
                    if hasattr(status, "log_metrics"):
                        status.log_metrics(row)
                    status.set(message=f"GRPO: {produced}/{max_samples} rollout samples")
                if run_dir is not None and save_every and done % save_every == 0:
                    sampler_state = {"skip": done, "produced": produced, "cursor": next_cursor}
                    _save_grpo_checkpoint(
                        model, tok, Path(run_dir), done, optimizer=opt, scheduler=scheduler,
                        sampler=sampler_state, prompt_sha256=prompt_sha256, rollouts=rollouts,
                        run_config=run_config, version_profile=version_profile, version_base=version_base,
                    )
                    _prune_grpo_checkpoints(Path(run_dir), save_total_limit)
                    last_saved_step = done
    finally:
        model.train(initial_mode)
        if log_fh is not None:
            log_fh.close()

    done = produced // rollouts
    if stopped and run_dir is not None and done > last_saved_step:
        _save_grpo_checkpoint(
            model, tok, Path(run_dir), done, optimizer=opt, scheduler=scheduler,
            sampler={"skip": done, "produced": produced, "cursor": next_cursor},
            prompt_sha256=prompt_sha256, rollouts=rollouts, run_config=run_config,
            version_profile=version_profile, version_base=version_base,
        )
        _prune_grpo_checkpoints(Path(run_dir), save_total_limit)

    summary: dict[str, Any] = {}
    if step_metrics:
        summary["mean_reward"] = round(sum(r["reward_mean"] for r in step_metrics) / len(step_metrics), 5)
        losses = [r["loss"] for r in step_metrics if "loss" in r]
        if losses:
            summary["final_loss"] = losses[-1]
    signal = summarize_spread(step_metrics, spreads)
    if signal["dead"]:
        log.warning("GRPO finished without learning anything: %s", signal["reason"])
        summary["no_learning_signal"] = True
        summary["no_learning_signal_reason"] = signal["reason"]
    summary["groups_with_spread"] = signal["groups_with_spread"]
    summary["groups"] = signal["groups"]
    return {"samples": produced, "steps": step_metrics, "rollout_log": str(rollout_log) if rollout_log else None, "stopped": stopped, **summary}
