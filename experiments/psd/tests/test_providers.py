"""Cached teacher answers: excluded items are skipped as in `tasks.load`."""

import json

import providers
from tasks import EXCLUDED


def test_provider_skips_excluded_items(tmp_path, monkeypatch):
    excluded = sorted(i for i in EXCLUDED if i.startswith("kodcode/selection/"))[0]
    kept = "kodcode/selection/99999"
    (tmp_path / "qwen7b").mkdir()
    with open(tmp_path / "qwen7b" / "kodcode.selection.jsonl", "w") as f:
        for i, ok in ((excluded, False), (kept, True)):
            f.write(json.dumps({"id": i, "answers": [1], "correct": [ok]}) + "\n")
    monkeypatch.setattr(providers, "CACHE", str(tmp_path))
    p = providers.Provider("qwen7b", ("kodcode",))
    assert excluded not in p.answers and p.selection_majority_accuracy("kodcode") == 1.0


def test_rewards_follow_the_providers_modal_answer():
    provider = ["a", "a", "b", None]
    assert providers.majority_reward(["a", "b", None, "c"], provider) == [1.0, 0.0, 0.0, 0.0]
    assert providers.norm_reward(["a", "b", None, "c"], provider) == [1.0, 0.5, 0.0, 0.0]
    assert providers.majority_reward(["a", None], [None, None]) == [0.0, 0.0]
