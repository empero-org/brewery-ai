"""Generation-cache safeguards for remote-code model profiles."""

from types import SimpleNamespace

from brewery_ai.train.infer import configure_generation_cache


def test_disable_generation_cache_updates_model_and_generation_config():
    model = SimpleNamespace(config=SimpleNamespace(use_cache=True), generation_config=SimpleNamespace(use_cache=True))
    info = SimpleNamespace(profile=SimpleNamespace(loading={"disable_generation_cache": True}))
    configure_generation_cache(model, info)
    assert model.config.use_cache is False
    assert model.generation_config.use_cache is False


def test_generation_cache_unchanged_for_standard_profiles():
    model = SimpleNamespace(config=SimpleNamespace(use_cache=True), generation_config=SimpleNamespace(use_cache=True))
    info = SimpleNamespace(profile=SimpleNamespace(loading={}))
    configure_generation_cache(model, info)
    assert model.config.use_cache is True
    assert model.generation_config.use_cache is True


def test_remote_code_profiles_also_disable_generation_cache_for_old_snapshots():
    model = SimpleNamespace(config=SimpleNamespace(use_cache=True), generation_config=SimpleNamespace(use_cache=True))
    info = SimpleNamespace(profile=SimpleNamespace(loading={"trust_remote_code": True}))
    configure_generation_cache(model, info)
    assert model.config.use_cache is False
    assert model.generation_config.use_cache is False
