"""Shareable training recipes (roadmap P6.2).

A recipe captures *how* to train - base model, method, objective, the hyperparameter
overrides that matter, and an eval suite - without the user's private data. Export one from
a draft or finished job, share the YAML, and `try` it against your own data: the setup is
cloned, the data is swapped. Recipes live in ``<project>/recipes/<name>.yaml``.

This is the control-plane half of "more people can fine-tune models their way": a
practitioner's tuned recipe becomes a portable file someone else runs on their own dataset.
`try_recipe` returns the arguments for ``propose_training_config`` (which re-fills every
hyperparameter inside the model's guidelines), so a recipe never smuggles out-of-bounds
settings onto another machine.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_args

import yaml

from brewery_ai import __version__
from brewery_ai.train.config import Method, Objective

# Single source of truth: a recipe may only carry an objective/method the trainer accepts
# (train.config's Literals), so exporting a kto/orpo/rm/grpo job and re-importing it works.
OBJECTIVES = get_args(Objective)
METHODS = get_args(Method)

NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")


def check_name(name: str) -> str:
    """Recipe names become file names (recipes/<name>.yaml): reject anything that could escape it."""
    if not isinstance(name, str) or not NAME_RE.match(name or ""):
        raise ValueError("recipe names may only contain letters, digits, '-', '_' and '.' (max 64 chars, start with a letter or digit)")
    return name


@dataclass
class Recipe:
    name: str
    base_model: str
    objective: str = "sft"
    method: str = "lora"
    overrides: dict[str, Any] = field(default_factory=dict)
    eval_suite_name: str | None = None
    eval_suite: dict[str, Any] | None = None
    notes: str = ""
    brewery_version: str = __version__

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "recipe_version": 1,
            "name": self.name,
            "base_model": self.base_model,
            "objective": self.objective,
            "method": self.method,
            "overrides": self.overrides,
            "notes": self.notes,
            "brewery_version": self.brewery_version,
        }
        if self.eval_suite_name:
            d["eval_suite_name"] = self.eval_suite_name
        if self.eval_suite:
            d["eval_suite"] = self.eval_suite
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Recipe:
        if not isinstance(d, dict):
            raise ValueError("a recipe must be a mapping")
        name, base_model = d.get("name"), d.get("base_model")
        if not name or not base_model:
            raise ValueError("a recipe needs a 'name' and a 'base_model'")
        name = check_name(str(name))
        objective, method = d.get("objective", "sft"), d.get("method", "lora")
        if objective not in OBJECTIVES:
            raise ValueError(f"unknown recipe objective {objective!r} (one of {', '.join(OBJECTIVES)})")
        if method not in METHODS:
            raise ValueError(f"unknown recipe method {method!r} (one of {', '.join(METHODS)})")
        return cls(
            name=str(name),
            base_model=str(base_model),
            objective=objective,
            method=method,
            overrides=dict(d.get("overrides") or {}),
            eval_suite_name=d.get("eval_suite_name"),
            eval_suite=d.get("eval_suite"),
            notes=str(d.get("notes") or ""),
            brewery_version=str(d.get("brewery_version") or __version__),
        )

    def to_proposal(self) -> dict[str, Any]:
        """The ``propose_training_config`` arguments that recreate this recipe's setup."""
        return {"objective": self.objective, "method": self.method, "overrides": dict(self.overrides)}


def recipes_dir(project: Any) -> Path:
    return Path(project.root) / "recipes"


def _recipe_path(project: Any, name: str) -> Path:
    return recipes_dir(project) / f"{check_name(name)}.yaml"


def save_recipe(project: Any, recipe: Recipe) -> Path:
    d = recipes_dir(project)
    d.mkdir(parents=True, exist_ok=True)
    path = _recipe_path(project, recipe.name)
    path.write_text(yaml.safe_dump(recipe.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def list_recipes(project: Any) -> list[str]:
    d = recipes_dir(project)
    return sorted(p.stem for p in d.glob("*.yaml")) if d.is_dir() else []


def load_recipe(project: Any, name: str) -> Recipe:
    path = _recipe_path(project, name)
    if not path.exists():
        raise FileNotFoundError(f"no recipe named {name!r} (available: {', '.join(list_recipes(project)) or 'none'})")
    return Recipe.from_dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def import_recipe(project: Any, path: str | Path) -> Recipe:
    """Validate a recipe file and install it into this project's ``recipes/``.

    An embedded ``eval_suite`` is materialised into the project's ``eval_suites/`` under its
    ``eval_suite_name`` (defaulting to the suite's own ``name``), so the imported recipe's
    ``try`` proposal always references a suite that exists in this project.
    """
    from brewery_ai import suites

    recipe = Recipe.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    if recipe.eval_suite:
        recipe.eval_suite_name = str(recipe.eval_suite_name or recipe.eval_suite.get("name") or recipe.name)
        suites.save_suite(project, recipe.eval_suite_name, recipe.eval_suite)
    save_recipe(project, recipe)
    return recipe


def try_recipe(project: Any, name: str, training_set: str) -> dict[str, Any]:
    """Clone a recipe's setup onto the user's own data: the proposal for ``propose_training_config``."""
    recipe = load_recipe(project, name)
    proposal = recipe.to_proposal()
    proposal["training_set"] = training_set
    if recipe.eval_suite_name:
        proposal["eval_suite_name"] = recipe.eval_suite_name
    return proposal


# -- export from an existing job ------------------------------------------------


def _load_job(project: Any, job_id: str):
    """A ``TrainJob`` from a draft or a finished run's ``job.yaml``."""
    from brewery_ai.train.config import TrainJob

    drafts = getattr(project.state, "drafts", None) or {}
    if job_id in drafts:
        return TrainJob.model_validate({k: v for k, v in drafts[job_id].items() if k != "_training_set"})
    record = project.job(job_id)
    if record and record.get("run_dir"):
        job_yaml = Path(record["run_dir"]) / "job.yaml"
        if job_yaml.exists():
            return TrainJob.load(job_yaml)
    # Direct train runs are not registered in project.state.jobs.
    # Search conventional run folders and direct folders beside the project file.
    for base in (Path(project.runs_dir), Path(project.root)):
        for job_yaml in sorted(base.glob("*/job.yaml")):
            try:
                raw = yaml.safe_load(job_yaml.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                continue
            if not isinstance(raw, dict):
                continue
            if raw.get("job_id") == job_id or job_yaml.parent.name == job_id:
                return TrainJob.model_validate(raw)
    raise FileNotFoundError(f"no draft, finished, or direct run job named {job_id!r}")


def _extract_overrides(job: Any) -> dict[str, Any]:
    """The re-proposable hyperparameter subset of a job (batch sizing stays the importer's call)."""
    o: dict[str, Any] = {
        "learning_rate": job.optim.learning_rate,
        "epochs": job.optim.epochs,
        "max_seq_len": job.data.max_seq_len,
        "optimizer": job.optim.optimizer,
        "scheduler": job.optim.scheduler,
    }
    if job.lora is not None:
        o["lora_rank"] = job.lora.rank
        o["lora_alpha"] = job.lora.alpha
    if job.dpo is not None:
        o["beta"] = job.dpo.beta
    return o


def export_recipe(project: Any, job_id: str, name: str, *, suite_name: str | None = None, notes: str = "") -> Recipe:
    """Export a draft or finished job as a shareable recipe (optionally attaching a stored suite)."""
    job = _load_job(project, job_id)
    recipe = Recipe(
        name=name,
        base_model=job.base_model,
        objective=job.objective,
        method=job.method,
        overrides=_extract_overrides(job),
        eval_suite_name=suite_name,
        notes=notes,
    )
    if suite_name:
        from brewery_ai import suites

        recipe.eval_suite = suites.load_named(project, suite_name)
    save_recipe(project, recipe)
    return recipe