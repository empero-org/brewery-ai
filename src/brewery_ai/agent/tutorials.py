"""Guided tutorials for common brewing goals, at two depths (roadmap P6.5).

Like :mod:`brewery_ai.agent.glossary`, the agent can always improvise; curated walkthroughs
keep the first mile correct and consistent, which matters most with small local backend
models. Each tutorial stores a ``plain`` and a ``technical`` step list; ``get_tutorial``
returns the depth that matches the user's level, so a beginner gets "collect examples and
train" while an expert gets the tool-shaped version (``import_dataset`` -> ``build_training_set``
-> ``propose_training_config`` -> eval/fix-up).

Surfaced through the ``show_tutorial`` core tool.
"""

from __future__ import annotations

import re
from typing import Any

TUTORIALS: dict[str, dict[str, Any]] = {
    "character-bot": {
        "title": "Brew a character / persona bot",
        "modality": "text",
        "goal": "A model that stays in a persona and speaks in one consistent voice.",
        "steps": {
            "plain": [
                "Collect 50-200 example conversations written the way your character talks.",
                "Pick a small base model to start with - Brewery suggests one that fits your computer.",
                "Import your examples as a dataset, then build a training set from them.",
                "Train a LoRA stage; Brewery sizes it to your GPU and tells you the time and cost first.",
                "Taste-test it. If the character drifts, add more examples in that voice and train again.",
            ],
            "technical": [
                "Curate 50-200 SFT traces with loss on assistant turns only; keep the persona in a system prompt and in every example.",
                "Select an instruct base that fits your VRAM (estimate_requirements); LoRA rank 16-32 is usually enough for style.",
                "import_dataset -> build_training_set(name='sft'); check dataset_stats token spread and clean_dataset for dupes/empties.",
                "propose_training_config(objective='sft') fills hyperparameters inside the model's guidelines; start_training, then watch_training.",
                "Evaluate with run_eval against an eval suite (persona-adherence checks). For drift, generate_fixup_data + a chained SFT stage (init_from), or DPO on persona pairs.",
            ],
        },
    },
    "domain-expert": {
        "title": "Brew a domain expert",
        "modality": "text",
        "goal": "A model that answers accurately in one field (law, medicine, your internal docs).",
        "steps": {
            "plain": [
                "Gather authoritative questions-and-answers, or documents, from your field.",
                "If you have raw documents, first teach the model the field with a continued-pretraining stage.",
                "Then train it on example questions with expert answers.",
                "Test with real questions and check it does not invent facts.",
            ],
            "technical": [
                "Ground it with a CPT stage on raw text (packed documents), then SFT on instruction traces.",
                "Chain CPT -> SFT with init_from so the SFT stage starts from the domain-adapted weights.",
                "Use an eval suite with factuality/format checks plus a judge_eval rubric; prefer RAG at inference for volatile facts rather than baking them into weights.",
                "Watch for catastrophic forgetting; mix in some general instruct data if the base drifts.",
            ],
        },
    },
    "style-transfer": {
        "title": "Brew a writing (or drawing) style",
        "modality": "any",
        "goal": "A model that writes - or draws - in one particular style.",
        "steps": {
            "plain": [
                "Collect examples that show the style: its tone, formatting and word choices.",
                "Style is cheap to teach - a small LoRA on 50-200 examples is often enough.",
                "Compare against the original model to confirm the style landed without losing ability.",
                "For images, collect 10-50 pictures of the style with short captions and a unique trigger word.",
            ],
            "technical": [
                "SFT LoRA (rank 8-16) on style-consistent traces, loss on assistant turns only.",
                "test_model with compare_with_base to isolate the style change from the base's ability.",
                "For image style, use an image LoRA: import_images -> caption_images -> a trigger word, then train and pick a checkpoint from the /gallery previews.",
            ],
        },
    },
    "dataset-classifier": {
        "title": "Brew a labeler / classifier",
        "modality": "text",
        "goal": "A small model that labels inputs (sentiment, category, routing).",
        "steps": {
            "plain": [
                "Collect examples labelled with the categories you care about.",
                "This is a small job - a compact base model with LoRA is usually enough.",
                "Test on examples it has not seen and check accuracy per category.",
            ],
            "technical": [
                "SFT on classification traces whose output is a single label; constrain the label set so the model does not ramble.",
                "Build an eval suite with a format check (output must be a valid label) and per-class accuracy via exact match or judge_eval.",
                "For high-volume or simple tasks a small encoder/embedding model can be cheaper than a generative LLM (roadmap P4.2).",
            ],
        },
    },
}

ALIASES = {
    "persona": "character-bot", "character": "character-bot", "chatbot": "character-bot", "roleplay": "character-bot",
    "expert": "domain-expert", "domain": "domain-expert", "rag": "domain-expert",
    "style": "style-transfer", "writing-style": "style-transfer", "art-style": "style-transfer",
    "classifier": "dataset-classifier", "classification": "dataset-classifier", "labeler": "dataset-classifier", "label": "dataset-classifier",
}


def _norm(use_case: str) -> str:
    """Canonical lookup key: lower-case, non-alphanumerics collapsed to single hyphens."""
    return re.sub(r"[^a-z0-9]+", "-", (use_case or "").strip().lower()).strip("-")


def get_tutorial(use_case: str, level: str) -> dict[str, Any] | None:
    """The guided walkthrough for ``use_case`` at ``level``'s depth, or None if unknown."""
    key = _norm(use_case)
    key = ALIASES.get(key, key)
    t = TUTORIALS.get(key)
    if t is None:
        return None
    steps = t["steps"]["plain"] if level in ("beginner", "hobbyist") else t["steps"]["technical"]
    return {"use_case": key, "title": t["title"], "modality": t["modality"], "goal": t["goal"], "steps": steps, "level": level}