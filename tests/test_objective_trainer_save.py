"""Every objective trainer must inherit the compile-safe save, not just the SFT one."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

pytestmark = pytest.mark.slow

from brewery_ai.train.compile_safe import make_compile_safe_trainer_class  # noqa: E402


def _tiny_lora():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained("hf-internal-testing/tiny-random-gpt2", dtype=torch.float32)
    return get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"]))


def _trainer(cls, model, out):
    from transformers import TrainingArguments

    return cls(model=model, args=TrainingArguments(output_dir=str(out), report_to=[]))


def test_the_factory_returns_one_shared_class():
    assert make_compile_safe_trainer_class() is make_compile_safe_trainer_class()


def test_shared_trainer_strips_the_orig_mod_prefix(tmp_path):
    """The regression: a compiled state dict must be saved without the prefix."""
    import torch

    model = _tiny_lora()
    trainer = _trainer(make_compile_safe_trainer_class(), torch.compile(model), tmp_path)
    trainer._save(str(tmp_path))

    safe = tmp_path / "adapter_model.safetensors"
    assert safe.exists() and safe.stat().st_size > 64


def test_shared_trainer_raises_on_an_empty_adapter(tmp_path):
    """A save that produces a 40-byte header must fail loudly, not silently."""
    import torch

    trainer = _trainer(make_compile_safe_trainer_class(), _tiny_lora(), tmp_path)
    # a state dict with no key peft recognises -> empty adapter
    with pytest.raises(RuntimeError, match="empty adapter"):
        trainer._save(str(tmp_path), state_dict={"nonsense.weight": torch.zeros(1)})


@pytest.mark.parametrize(
    "module,factory,args",
    [
        ("brewery_ai.train.dpo", "make_dpo_trainer_class", ()),
        ("brewery_ai.train.kto", "make_kto_trainer_class", ()),
        ("brewery_ai.train.orpo", "make_orpo_trainer_class", ()),
        ("brewery_ai.train.reward", "make_reward_trainer_class", (None,)),
    ],
)
def test_objective_trainers_inherit_the_guard(module, factory, args):
    import importlib

    mod = importlib.import_module(module)
    cls = getattr(mod, factory)(*args)
    assert issubclass(cls, make_compile_safe_trainer_class())


def test_objective_trainers_strip_the_prefix(tmp_path):
    """Each objective trainer, driven through _save, must write a real adapter."""
    import torch

    from brewery_ai.train.dpo import make_dpo_trainer_class
    from brewery_ai.train.kto import make_kto_trainer_class
    from brewery_ai.train.orpo import make_orpo_trainer_class
    from brewery_ai.train.reward import make_reward_trainer_class

    model = _tiny_lora()
    compiled = torch.compile(model)
    prefixed = {f"_orig_mod.{k}": v for k, v in model.state_dict().items()}
    factories = (make_dpo_trainer_class, make_kto_trainer_class, make_orpo_trainer_class, make_reward_trainer_class)

    for i, factory in enumerate(factories):
        cls = factory(None) if factory is make_reward_trainer_class else factory()
        out = tmp_path / str(i)
        trainer = _trainer(cls, compiled, out)
        trainer._save(str(out), state_dict=dict(prefixed))
        safe = out / "adapter_model.safetensors"
        assert safe.exists() and safe.stat().st_size > 64, f"{factory.__name__} saved an empty adapter"