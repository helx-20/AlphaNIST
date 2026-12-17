"""Save a portable summary without machine-specific paths or model weights."""
import hashlib
import json
from pathlib import Path


def summarize(run):
    root = Path("runs") / run
    shared = run.startswith("shared-")
    rows = [json.loads(line) for line in (root / "log.jsonl").read_text().splitlines()]
    assert [r["it"] for r in rows] == list(range(1, 41))
    cfg = json.loads((root / "config.json").read_text())
    assert cfg["sampler"] == run.split("-", 1)[1]
    assert cfg["tasks"] == ("all20" if shared else "R16")
    assert cfg["envs"] == (128 if shared else 256)
    assert cfg["seed"] == 0 and cfg["steps"] == 32
    assert cfg["full_clock"] and cfg["action_rate_coef"] == 0
    assert rows[-1]["transitions"] == cfg["envs"] * cfg["steps"] * 40
    ev = json.loads((root / ("quick_eval.json" if shared else "eval.json")).read_text())
    n = ev["overall"]["n"]
    assert n == (100 if shared else 160)
    assert len(ev["per_task"]) == (20 if shared else 1)
    if shared:
        assert ev["mode"] == cfg["sampler"] and ev["tasks_seen"] == 20
        assert ev["episodes_train"] == sum(r["episodes"] for r in rows)
    wins = round(n * ev["overall"]["mean"])
    for key in ("per_task", "per_family"):
        assert sum(v["n"] for v in ev[key].values()) == n
        assert sum(round(v["n"] * (v["mean"] or 0)) for v in ev[key].values()) == wins
    result = dict(run=run, seed=cfg["seed"], sampler=cfg["sampler"], steps=rows[-1]["transitions"],
                  checkpoint_sha256=hashlib.sha256((root / "model_000040.pt").read_bytes()).hexdigest(),
                  completed=sum(r["episodes"] for r in rows),
                  training_wins=sum(round(r["episodes"] * r["success"]) for r in rows),
                  eval_wins=wins, eval_n=n, eval_safety=round(n * ev["overall"]["safety"]),
                  visited_fraction=rows[-1]["visited"], by_task=ev["per_task"], by_family=ev["per_family"])
    if "risk" in run:
        assert result["completed"] == rows[-1]["finished"]
        result.update(final_q_ratio=rows[-1]["q_max"] / rows[-1]["q_min"],
                      min_transition_ess_fraction=min(r["ess_frac"] for r in rows),
                      max_raw_ratio=max(r["iw_max"] for r in rows), completed_at_last_fit=rows[-1]["fitted"])
    return result


if __name__ == "__main__":
    runs = ["pilot-uniform", "pilot-beta", "pilot-risk", "pilot-risk_iw", "shared-beta", "shared-risk_iw"]
    results = [summarize(run) for run in runs]
    Path("pilot_results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for row in results:
        print({k: v for k, v in row.items() if k not in ("by_task", "by_family", "checkpoint_sha256")})
