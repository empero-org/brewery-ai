"""Training set assembly: the held-out split stays held out."""

from __future__ import annotations

from collections import Counter

import pytest

from brewery_ai.data.prepare import build_training_set, iter_records, write_records


def _question(record):
    return record["messages"][0]["content"]


@pytest.mark.parametrize("repeat", [1, 2, 3])
def test_repeated_records_never_reach_both_train_and_eval(tmp_path, repeat):
    rows = [{"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]} for i in range(200)]
    write_records(tmp_path / "facts.jsonl", rows)

    report = build_training_set(tmp_path, [{"name": "facts", "repeat": repeat}], eval_fraction=0.1)
    train = Counter(_question(r) for r in iter_records(report["train"]))
    held_out = Counter(_question(r) for r in iter_records(report["eval"]))

    assert not train.keys() & held_out.keys()
    assert len(held_out) == report["num_eval"] == 20  # every eval record is distinct
    assert len(train) == 180 and set(train.values()) == {repeat}  # upsampling still applies to train
