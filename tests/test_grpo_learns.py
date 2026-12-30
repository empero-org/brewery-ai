"""W0.1/W0.2: GRPO must actually learn, and the KL guard must exist.

Every GB10 GRPO run on this box reported `advantage_mean: 0.0`, `kl: 0.0`,
`loss: -0.0` at every step and still said `state: completed`. Two causes:

- every group had a **constant** reward, so the group-relative advantage was
  identically zero and the update did nothing (nothing flagged it);
- the runner never passed a `ref_model`, so the KL penalty - the documented
  reward-hacking guard - was always exactly 0.

The learning test uses a tiny model with a small vocabulary, so a rollout can
actually contain the right token: with a 150k-token vocabulary a random model
never emits the right one, and the test would only reproduce the dead run.
"""

from __future__ import annotations

import types

import pytest

try:  # a plain import (not importorskip) so `torch.nn.Module` resolves as a base class
    import torch
    import torch.nn
except ImportError:  # pragma: no cover - torch is a hard requirement for these tests
    pytest.skip("torch is not installed", allow_module_level=True)

from brewery_ai.train import rl_losses as RL  # noqa: E402 - after the torch import

# -- W0.1a: a constant reward must be flagged ---------------------------------

def test_a_constant_group_produces_a_zero_advantage():
    """The mechanism behind the no-op: a constant group has no relative signal."""
    rewards = torch.tensor([1.0, 1.0, 1.0, 1.0])
    adv = RL.grpo_advantage(rewards, 4)
    assert torch.allclose(adv, torch.zeros(4)), "a constant group must have a zero advantage"


def test_the_group_spread_is_measurable():
    """The guard needs to know how much the rewards inside a group differ."""
    from brewery_ai.train.grpo import group_spread

    assert group_spread(torch.tensor([1.0, 1.0, 1.0, 1.0])) == pytest.approx(0.0)
    assert group_spread(torch.tensor([0.0, 1.0, 0.0, 1.0])) == pytest.approx(1.0)


def test_grpo_reports_a_dead_run_when_no_group_ever_varies():
    """A run where every group is constant has learned nothing: it must say so."""
    from brewery_ai.train.grpo import summarize_spread

    rows = [{"step": 1, "reward_mean": 0.0, "advantage_mean": 0.0}, {"step": 2, "reward_mean": 1.0, "advantage_mean": 0.0}]
    report = summarize_spread(rows, spreads=[0.0, 0.0])
    assert report["dead"] is True
    assert "reward" in report["reason"].lower()


def test_grpo_does_not_call_a_run_dead_when_something_varied():
    from brewery_ai.train.grpo import summarize_spread

    report = summarize_spread([{"step": 1}], spreads=[0.0, 0.5])
    assert report["dead"] is False


def test_a_mismatched_group_size_is_refused():
    """`rollouts` and the number of rewards have to agree, or the groups are wrong."""
    from brewery_ai.train.grpo import grpo_policy_loss

    logps = torch.zeros(3, requires_grad=True)
    with pytest.raises(ValueError, match="group"):
        grpo_policy_loss(logps, None, torch.tensor([1.0, 0.0, 1.0]), 4)


def test_a_mismatched_group_size_is_refused_in_the_advantage():
    with pytest.raises(ValueError):
        RL.grpo_advantage(torch.tensor([1.0, 0.0, 1.0]), 4)


# -- W0.2: the KL guard must exist --------------------------------------------

def test_the_kl_penalty_is_not_zero_when_a_reference_model_is_given():
    """`kl_beta` is documented as the reward-hacking guard; it has to do something."""
    from brewery_ai.train.grpo import grpo_policy_loss

    policy = torch.tensor([-1.0, -2.0], requires_grad=True)
    ref = torch.tensor([-1.5, -2.5])
    rewards = torch.tensor([1.0, 0.0])
    loss, m = grpo_policy_loss(policy, ref, rewards, 2, kl_beta=0.1)
    assert m["kl"].item() != 0.0, "the KL must be measured against the reference model"


def test_the_kl_penalty_changes_the_loss():
    from brewery_ai.train.grpo import grpo_policy_loss

    policy = torch.tensor([-1.0, -2.0], requires_grad=True)
    ref = torch.tensor([-1.5, -2.5])
    rewards = torch.tensor([1.0, 0.0])
    with_ref, _ = grpo_policy_loss(policy, ref, rewards, 2, kl_beta=0.1)
    without, _ = grpo_policy_loss(policy, None, rewards, 2, kl_beta=0.1)
    assert not torch.isclose(with_ref, without), "the KL term must be part of the loss"


def test_the_runner_passes_a_reference_model():
    """The runner never passed one, so `kl` was always 0.0."""
    import inspect

    import brewery_ai.train.runner as runner_mod

    src = inspect.getsource(runner_mod.run_text)
    assert "ref_model=" in src, "the runner must pass a reference model to grpo_train"
    assert "grpo_reference(" in src, "the runner must build the reference policy"


def test_a_lora_run_uses_the_base_model_as_the_reference():
    """With the adapter off, the model *is* the starting policy - and it is free."""
    from brewery_ai.train.grpo import grpo_reference

    class FakePeft:
        def disable_adapter(self):
            raise AssertionError("not used here")

        def parameters(self):
            return iter(())

    class Job:
        method = "lora"
        grpo = types.SimpleNamespace(kl_beta=0.04)

    ref, is_base = grpo_reference(FakePeft(), Job())
    assert ref is not None and is_base is True


def test_no_kl_beta_means_no_reference():
    from brewery_ai.train.grpo import grpo_reference

    class Job:
        method = "lora"
        grpo = types.SimpleNamespace(kl_beta=0.0)

    ref, is_base = grpo_reference(object(), Job())
    assert ref is None and is_base is False


def test_the_loop_measures_a_non_zero_kl_against_the_reference():
    """`kl: 0.0` in the status file meant "there was no reference at all"."""
    from brewery_ai.train.grpo import grpo_train

    model = TinyLM()
    reference = TinyLM()
    out = grpo_train(
        model, TinyTok(), [[2]] * 8, _right_token_verifier(),
        rollouts=4, max_samples=32, epochs=1.0, max_new_tokens=4, temperature=1.0, lr=5e-2,
        kl_beta=0.1, ref_model=reference,
    )
    assert out["steps"]
    assert any(s["kl_active"] for s in out["steps"]), "the KL guard must be active"
    assert any(s["kl"] != 0.0 for s in out["steps"]), f"the KL must be measured: {out['steps']}"


def test_the_loop_says_the_kl_guard_is_inactive_without_a_reference():
    from brewery_ai.train.grpo import grpo_train

    model = TinyLM()
    out = grpo_train(
        model, TinyTok(), [[2]] * 4, _right_token_verifier(),
        rollouts=4, max_samples=16, epochs=1.0, max_new_tokens=4, temperature=1.0, kl_beta=0.1,
    )
    assert all(not s["kl_active"] for s in out["steps"]), "there is no reference: the guard is off"
    assert all(s["kl"] == 0.0 for s in out["steps"])


def test_disabling_the_adapter_gives_the_starting_policy():
    """The reference for a LoRA run is the model with the adapter switched off."""
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from brewery_ai.train.grpo import _without_adapter

    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                      max_position_embeddings=128, tie_word_embeddings=True)
    torch.manual_seed(0)
    model = get_peft_model(Qwen3ForCausalLM(cfg), LoraConfig(r=4, target_modules=["q_proj"], task_type="CAUSAL_LM"))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.05)  # LoRA's B starts at zero, so the adapter does nothing yet

    ids = torch.tensor([[1, 2, 3]])
    mask = torch.ones_like(ids)
    with_adapter = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    with _without_adapter(model):
        without = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    assert not torch.allclose(with_adapter, without), "the adapter must be off for the reference"


# -- W0.1b: GRPO must actually learn -------------------------------------------

class TinyLM(torch.nn.Module):
    """A one-layer model over a small vocabulary.

    Small enough that a random model emits the wanted token often enough for a group
    to vary - which is what gives GRPO a signal to learn from.
    """

    VOCAB = 16
    RIGHT = 5   # the token the verifier wants

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(self.VOCAB, 12)
        self.head = torch.nn.Linear(12, self.VOCAB)

    def forward(self, input_ids=None, attention_mask=None, use_cache=False, **kw):
        return types.SimpleNamespace(logits=self.head(self.emb(input_ids)))

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=4, do_sample=True, temperature=1.0,
                 num_return_sequences=1, pad_token_id=None, eos_token_id=None, **kw):
        out = input_ids.repeat_interleave(num_return_sequences, dim=0)
        cur = out
        for _ in range(max_new_tokens):
            logits = self.head(self.emb(cur))[:, -1, :] / max(temperature, 1e-5)
            probs = torch.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


class TinyTok:
    """A tokenizer over the same small vocabulary."""

    eos_token_id = 1
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [2]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(i)) for i in ids)


def _right_token_verifier():
    class Verifier:
        def verify(self, prompt: str, completion: str) -> float:
            return 1.0 if str(TinyLM.RIGHT) in completion.split() else 0.0

    return Verifier()


def test_grpo_learns_on_a_toy_task():
    """The headline claim: GRPO's reward must go up.

    The task: emit token 5. A group where one rollout has it and the others do not
    has a real advantage, and the update has to push the policy towards it.
    """
    from brewery_ai.train.grpo import grpo_train

    model = TinyLM()
    out = grpo_train(
        model, TinyTok(), [[2]] * 12, _right_token_verifier(),
        rollouts=4, max_samples=4 * 40, epochs=1.0, max_new_tokens=4, temperature=1.0, lr=5e-2,
    )
    steps = out["steps"]
    assert steps, "the run did no steps"
    spreads = [s["reward_spread"] for s in steps]
    assert max(spreads) > 0, f"no group ever varied: {steps}"
    first = sum(s["reward_mean"] for s in steps[:3]) / 3
    last = sum(s["reward_mean"] for s in steps[-3:]) / 3
    assert last > first, f"the reward did not rise: first {first}, last {last}, steps {steps}"


def test_grpo_says_so_when_it_learns_nothing():
    """A run where every group is constant must not be filed under "completed"."""
    from brewery_ai.train.grpo import grpo_train

    class ConstantVerifier:
        def verify(self, prompt: str, completion: str) -> float:
            return 0.0

    model = TinyLM()
    out = grpo_train(
        model, TinyTok(), [[2]] * 4, ConstantVerifier(),
        rollouts=4, max_samples=16, epochs=1.0, max_new_tokens=4, temperature=1.0,
    )
    assert out.get("no_learning_signal") is True
    assert "reward" in out["no_learning_signal_reason"].lower()


@pytest.mark.slow
def test_grpo_on_a_real_model_reports_a_dead_run(tiny_model_dir):
    """On a real model the guard has to fire: a random model solves nothing."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from brewery_ai.train.grpo import grpo_train
    from brewery_ai.verifiers import ExactMatchVerifier

    tok = AutoTokenizer.from_pretrained(str(tiny_model_dir))
    model = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir))
    prompts = [tok.encode("Answer with the number 42.\nAnswer:", add_special_tokens=False) for _ in range(3)]

    verifier = ExactMatchVerifier(expected="42")
    out = grpo_train(model, tok, prompts, verifier, rollouts=2, max_samples=6, epochs=1.0, max_new_tokens=6, temperature=1.0)
    assert out["samples"] == 6
    # every group of a random model has the same reward, so the run must say so
    assert out.get("no_learning_signal") is True, out


# -- the verifier must not be able to fake the reward --------------------------

def test_a_verifier_that_cannot_be_loaded_stops_the_run():
    """The cause of the four dead GB10 runs: the verifier module was not importable.

    It scored every rollout 0.0, every group was constant, every advantage was
    zero, and the run still reported "completed".
    """
    from brewery_ai.verifiers import CallableVerifier, VerifierError

    v = CallableVerifier(path="grpo_verifier:score")  # the module that was missing
    with pytest.raises(VerifierError, match="grpo_verifier"):
        v.verify("p", "c")


def test_the_runner_checks_the_verifier_before_the_first_rollout():
    """A broken verifier must stop the run before it burns GPU time."""
    import inspect

    import brewery_ai.train.runner as runner_mod

    src = inspect.getsource(runner_mod.run_text)
    assert "ensure_loadable" in src, "the runner must load the verifier before the loop"


# -- the KL penalty must push the policy back, not reward the drift ------------

def test_the_kl_penalty_is_positive_when_the_policy_has_drifted():
    """`KL(policy || reference)` is positive once the policy drifts.

    With the sign flipped (`ref - policy`) the penalty went *negative* for a drifted
    policy, so the "reward-hacking guard" rewarded the drift it was meant to prevent.
    """
    from brewery_ai.train.grpo import grpo_policy_loss

    policy = torch.tensor([-1.0, -2.0], requires_grad=True)   # drifted: higher log-prob
    ref = torch.tensor([-3.0, -4.0])                           # the reference policy
    rewards = torch.tensor([1.0, 0.0])
    _, m = grpo_policy_loss(policy, ref, rewards, 2, kl_beta=0.1)
    assert m["kl"].item() > 0, f"a drifted policy must have a positive KL, got {m['kl'].item()}"


def test_the_kl_penalty_makes_a_drifted_policy_more_expensive():
    """The penalty has to grow with the drift - otherwise it does not guard anything."""
    from brewery_ai.train.grpo import grpo_policy_loss

    rewards = torch.tensor([1.0, 0.0])
    ref = torch.tensor([-3.0, -4.0])
    small = torch.tensor([-1.0, -2.0])
    large = torch.tensor([1.0, 2.0])
    _, m_small = grpo_policy_loss(small, ref, rewards, 2, kl_beta=0.1)
    _, m_large = grpo_policy_loss(large, ref, rewards, 2, kl_beta=0.1)
    assert m_large["kl"].item() > m_small["kl"].item(), "a bigger drift must cost more"


def test_the_kl_penalty_pulls_a_drifted_policy_back():
    """The gradient of the penalty must point towards the reference."""
    from brewery_ai.train.rl_losses import policy_gradient_loss

    policy = torch.tensor([-1.0, -2.0], requires_grad=True)
    ref = torch.tensor([-3.0, -4.0])
    advantages = torch.zeros(2)
    policy_gradient_loss(policy, advantages, ref_logprobs=ref, beta=0.5).backward()
    # d/dpolicy of beta * (policy - ref) is +beta: the step lowers policy towards ref
    assert policy.grad is not None
    assert torch.all(policy.grad > 0), "the penalty must push the log-probs down towards the reference"
