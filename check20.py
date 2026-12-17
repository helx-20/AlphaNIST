"""Check the shared pilot and evaluate a small, fixed uniform sample per task."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from assembly_policy.evaluate import TorchPolicy, env_config, evaluate
from assembly_policy.train import load_banks
from assembly_policy.sim.tasks import resolve_tasks
from assembly_policy.rl.risk import RiskSampler


def check(mode):
    root = Path("runs/shared-" + mode)
    rows = list(map(json.loads, (root / "log.jsonl").read_text().splitlines()))
    assert len(rows) == 40 and rows[-1]["transitions"] == 40 * 128 * 32
    tasks = resolve_tasks("all20")
    states, task, family = load_banks(tasks, "banks20")
    assert len(tasks) == 20
    assert np.all(np.bincount(5 * task + family, minlength=100) == 8)
    s = torch.load(root / "sampler.pt", map_location="cpu", weights_only=False)
    assert np.array_equal(s["cnt"].sum(), sum(r["episodes"] for r in rows))
    assert np.all(np.bincount(task, weights=s["cnt"], minlength=20) > 0)
    if mode == "risk_iw":
        sampler = RiskSampler(states, task, family, 0)
        sampler.load_state_dict(s)
        assert sampler.fitted > 0 and sampler.total == s["cnt"].sum()
        assert np.allclose(sampler.q.sum(), 1.) and np.min(sampler.q) >= .2 / len(states)
        assert any(r["iw_max"] > 1.0001 for r in rows)
        assert max(r["iw_max"] for r in rows) <= 5.0001
    policy = TorchPolicy(root / "model_000040.pt", tasks)
    # Lower-budget diagnostic only. Same action RNG and same bank draws in both arms.
    res = evaluate(policy, tasks, "banks20", env_config(policy.args, 24), seeds=(0,), trials=5)
    res["mode"] = mode
    res["episodes_train"] = int(s["cnt"].sum())
    res["tasks_seen"] = 20
    res["visited_fraction"] = rows[-1]["visited"]
    if mode == "risk_iw":
        res["proposal_max_min"] = float(sampler.q.max() / sampler.q.min())
        res["min_rollout_ess_fraction"] = min(r["ess_frac"] for r in rows)
        res["max_draw_weight"] = max(r["iw_max"] for r in rows)
        res["labels_used_at_last_refresh"] = sampler.fitted
    (root / "quick_eval.json").write_text(json.dumps(res, indent=2))
    print(mode, res["overall"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["beta", "risk_iw"])
    check(parser.parse_args().mode)
