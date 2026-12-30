"""Losses for the preference / RL objectives beyond DPO (worker side, pure torch).

Each is a small tensor function so the *math* is unit-testable without a GPU; the HF Trainer
wrappers and the runner/data wiring live in the per-objective modules and are exercised in
integration. Equations follow the cited papers - **verify against a reference implementation
(TRL / the paper) before production**, especially ORPO's odds-ratio term, which is implemented
here as the published NLL + preference-margin structure.

* :func:`kto_loss`          - KTO (Kahneman-Tversory Optimization), single labelled answers.
* :func:`bradley_terry_loss` - the ranking loss behind a reward model.
* :func:`orpo_loss`         - ORPO, reference-free SFT + preference in one stage.
* :func:`grpo_advantage`    - GRPO group-relative advantages.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def kto_loss(policy_logps: torch.Tensor, ref_logps: torch.Tensor, labels: torch.Tensor, beta: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    """KTO (Kahneman-Tversky Optimization; Amini et al. 2024) for single, label-tagged answers.

    Unlike DPO this needs no pairs - each completion carries a ``label`` (1.0 desirable,
    0.0 undesirable). ``logratio = policy - ref`` per sequence; ``z0 = clamp(mean(-logratio), 0)``
    is the detached batch KL baseline. The BCE-style hinge pushes desirable answers' log-ratio
    above ``z0`` and undesirable ones below it. Returns ``(loss, rewards)`` where
    ``rewards = beta * logratio`` (detached) feeds accuracy/margin metrics.
    """
    logratio = policy_logps - ref_logps
    z0 = (-logratio).mean().detach().clamp_min(0.0)
    delta = beta * (logratio - z0)
    per = torch.where(labels > 0.5, -F.logsigmoid(delta), -F.logsigmoid(-delta))
    return per.mean(), (beta * logratio).detach()


def bradley_terry_loss(chosen_scores: torch.Tensor, rejected_scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reward-model ranking loss: ``-log sigmoid(r_chosen - r_rejected)`` (Bradley-Terry).

    ``chosen_scores`` / ``rejected_scores`` are the scalar reward head's outputs per pair.
    Returns ``(loss, accuracy)`` with ``accuracy`` = the fraction of pairs ranked correctly
    (detached), the metric a reward model is judged by.
    """
    diff = chosen_scores - rejected_scores
    loss = -F.logsigmoid(diff).mean()
    accuracy = (diff > 0).float().mean().detach()
    return loss, accuracy


def orpo_loss(chosen_logps: torch.Tensor, rejected_logps: torch.Tensor, chosen_lengths: torch.Tensor, rejected_lengths: torch.Tensor, alpha: float = 0.1) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """ORPO (Hong et al. 2024, arXiv:2403.07691): reference-free SFT + preference in one stage.

    ``L = L_SFT + alpha * L_OR``. ``L_SFT`` is the length-normalised chosen NLL ``-mean(logp_c/|y_c|)``.
    ``L_OR = -log sigmoid(log-odds-ratio)``, the odds built from length-normalised sequence
    probabilities ``p = exp(logp/|y|)`` (``odds = p/(1-p)``), exactly as in the authors' trainer::

        log_odds = (c - r) - (log(1 - e^c) - log(1 - e^r)),   c = logp_c/|y_c|,  r = logp_r/|y_r|

    ORPO needs **no reference model** (its point). ``exp`` is clamped just below 1 so the log-odds
    stays finite for degenerate inputs. Returns ``(loss, {"nll", "orpo"})`` with both terms detached
    for logging. The earlier ``c - r`` margin was this formula's first-order approximation
    (``log(1-p) -> 0`` when p is small); this is the published odds-ratio term, cross-checked
    against Hong et al. 2024.
    """
    c = chosen_logps / chosen_lengths.clamp_min(1)
    r = rejected_logps / rejected_lengths.clamp_min(1)
    nll = -c.mean()
    # log-odds ratio: log(p_c/(1-p_c)) - log(p_r/(1-p_r)), p = exp(length-normalised logprob)
    log_odds = (c - r) - (torch.log1p(-torch.exp(c).clamp(max=1 - 1e-7)) - torch.log1p(-torch.exp(r).clamp(max=1 - 1e-7)))
    orpo = -F.logsigmoid(log_odds).mean()
    loss = nll + alpha * orpo
    return loss, {"nll": nll.detach(), "orpo": orpo.detach()}


def grpo_advantage(rewards: torch.Tensor, group_size: int, eps: float = 1e-8) -> torch.Tensor:
    """GRPO (Shao et al. 2024) group-relative advantages.

    ``rewards`` holds the sampled completions' rewards, grouped per prompt: the first
    ``group_size`` belong to prompt 0, and so on. The advantage is the reward centred and
    scaled within its group, ``(r - mean) / (std + eps)`` - GRPO's substitute for a value model.
    Returns a flat ``[N]`` advantage tensor (detached; the KL penalty is applied upstream).
    """
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if rewards.numel() % group_size != 0:
        # Reshaping to (-1, group_size) would silently drop the leftovers (or pair rewards
        # with the wrong completions), so the group structure has to line up.
        raise ValueError(f"{rewards.numel()} rewards do not split into groups of {group_size}")
    # Centre and scale in float64: the rewards can be large with a small spread (e.g. 5.68 with
    # a std of 0.005), and float32 then loses the low bits of (r - mean). Dividing that error by
    # the small std amplified it to ~1e-4, so the advantages were not exactly zero-mean per
    # group - which is the whole point of GRPO's group-relative baseline.
    r = rewards.double().reshape(-1, group_size)
    mean = r.mean(dim=1, keepdim=True)
    # unbiased=False only for a one-sample group: its unbiased std is NaN, which turned the
    # advantage into NaN instead of 0 (a one-sample group has no relative signal).
    std = r.std(dim=1, keepdim=True, unbiased=group_size > 1)
    return ((r - mean) / (std + eps)).reshape(-1).float()


def policy_gradient_loss(logprobs: torch.Tensor, advantages: torch.Tensor, ref_logprobs: torch.Tensor | None = None, beta: float = 0.0) -> torch.Tensor:
    """The GRPO/PPO-style surrogate: ``-mean(advantage * logprob)`` (+ an optional KL-to-reference
    penalty ``beta * mean(logprobs - ref_logprobs)``). ``logprobs`` and ``advantages`` are flat
    per-token tensors of the same shape; returns a scalar differentiable in ``logprobs``.

    The penalty uses ``logprobs - ref_logprobs`` (the k1 estimate of ``KL(policy || reference)``),
    which is positive once the policy has drifted. The other way round it goes negative for a
    drifted policy, so the "reward-hacking guard" rewarded the drift it was meant to prevent.
    """
    if logprobs.shape != advantages.shape:
        raise ValueError(f"logprobs {tuple(logprobs.shape)} and advantages {tuple(advantages.shape)} must match")
    loss = -(advantages * logprobs).mean()
    if ref_logprobs is not None and beta:
        loss = loss + beta * (logprobs - ref_logprobs).mean()
    return loss


def contrastive_loss(anchor: torch.Tensor, positive: torch.Tensor, negatives: torch.Tensor | None = None, temperature: float = 0.05) -> torch.Tensor:
    """InfoNCE / MultipleNegativesRanking loss for embedding & classifier training (roadmap P4.2).

    ``anchor``/``positive`` are ``[B, D]`` embeddings; each anchor's positive must score above its
    negatives. With ``negatives=None`` the other batch rows are the in-batch negatives (the standard
    sentence-embedding recipe); pass a shared ``[K, D]`` ``negatives`` tensor for explicit ones.
    ``temperature`` scales the similarity logits. Returns a scalar differentiable in the embeddings.
    """
    import torch.nn.functional as F

    a = F.normalize(anchor, dim=-1)
    p = F.normalize(positive, dim=-1)
    if negatives is None:
        logits = (a @ p.t()) / temperature  # [B, B]: the diagonal are the positive pairs
        labels = torch.arange(a.shape[0], device=a.device)
    else:
        n = F.normalize(negatives, dim=-1)  # [K, D] shared negatives
        pos = (a * p).sum(-1, keepdim=True) / temperature  # [B, 1]
        neg = (a @ n.t()) / temperature  # [B, K]
        logits = torch.cat([pos, neg], dim=1)
        labels = torch.zeros(a.shape[0], dtype=torch.long, device=a.device)
    return F.cross_entropy(logits, labels)



def simpo_loss(chosen_logps: torch.Tensor, rejected_logps: torch.Tensor, chosen_lengths: torch.Tensor, rejected_lengths: torch.Tensor, beta: float = 2.0, gamma: float = 0.5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SimPO (Meng et al. 2024): reference-free preference loss with a target reward margin.

    Log-probs are length-normalised (average per token), scaled by beta, and the chosen side
    has to beat the rejected side by gamma before the sigmoid loss flattens out.
    """
    chosen = beta * chosen_logps / chosen_lengths.clamp(min=1)
    rejected = beta * rejected_logps / rejected_lengths.clamp(min=1)
    loss = -F.logsigmoid(chosen - rejected - gamma).mean()
    return loss, chosen.detach(), rejected.detach()


def ipo_loss(policy_c: torch.Tensor, policy_r: torch.Tensor, ref_c: torch.Tensor, ref_r: torch.Tensor, beta: float = 0.1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """IPO (Azar et al. 2024): squared loss on the gap between the policy and reference margins.

    Replaces the sigmoid in DPO with a squared error against the target gap 1/(2*beta), which
    stops the preference margin from being pushed arbitrarily far apart.
    """
    policy_gap = policy_c - policy_r
    ref_gap = ref_c - ref_r
    loss = ((policy_gap - ref_gap - 1.0 / (2.0 * beta)) ** 2).mean()
    return loss, (policy_c - ref_c).detach(), (policy_r - ref_r).detach()


def dr_grpo_advantage(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    """Dr. GRPO (Liu et al. 2025): the group mean baseline without the std division.

    Dividing by the group std biases updates towards low-variance (often wrong) groups and
    grows with the response length; Dr. GRPO keeps only the centred reward.
    """
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    r = rewards.float().reshape(-1, group_size)
    return (r - r.mean(dim=1, keepdim=True)).reshape(-1)
