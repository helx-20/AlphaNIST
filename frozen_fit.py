"""Estimate entry-level failure risk using training resets only."""
import json
import mujoco
import numpy as np
import torch
from scipy.stats import rankdata
from frozen_rollout import ROOT, BASE, TASKS, digest
from assembly_policy.rl.risk import RiskSampler


def dataset(split, mode="base"):
    states, tasks, families, outcomes = [], [], [], []
    count = 64 if split == "train" else 32
    policy = BASE if mode == "base" else ROOT.parent / "runs" / ("warm-" + mode) / "model_000040.pt"
    sha = digest(policy)
    for j, task in enumerate(TASKS):
        path = ROOT / "banks" / f"{task}_{split}.npz"
        z = np.load(path)
        roll = np.load(ROOT / mode / path.name)
        assert roll["model"] == sha and roll["bank"] == digest(path)
        assert np.array_equal(z["family"], roll["family"])
        assert np.array_equal(np.bincount(z["family"]), [count]*5)
        y = roll["outcomes"]
        assert y.shape == (5*count, 4) and (y[:, :3].sum(1) == 1).all()
        states.append(z["states"])
        families.append(z["family"])
        tasks.append(np.full(len(y), j))
        outcomes.append(y)
    return tuple(map(np.concatenate, (states, tasks, families, outcomes)))


def rates(y, score):
    pos = int(y.sum())
    k = len(y) // 10
    top = np.argsort(-score, kind="stable")[:k]
    auc = (rankdata(score)[y == 1].sum() - pos*(pos+1)/2) / (pos*(len(y)-pos)) if 0 < pos < len(y) else None
    return dict(n=len(y), failures=pos, auc=auc, brier=float(np.mean((score-y)**2)),
                top_decile_failures=int(y[top].sum()), top_n=k, predicted_mean=float(score.mean()))


def fit():
    s, t, f, out = dataset("train")
    v, vt, vf, vo = dataset("eval")
    for i in range(20):
        keys = lambda a: {tuple(r.round(9)) for r in a[:, 1:]}
        assert not keys(s[t == i]) & keys(v[vt == i])
    y, vy = 1 - out[:, 0], 1 - vo[:, 0]
    assert 0 < y.sum() < len(y)
    sampler = RiskSampler(s, t, f, 0)
    sampler.update(np.arange(len(s)), out[:, 0])
    # Fixed training schedule, no validation-dependent choice or class rebalancing.
    rng = np.random.default_rng(802)
    for _ in range(12):
        for ix in np.array_split(rng.permutation(len(y)), 25):
            z = sampler.net(sampler.x[ix]).flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, torch.tensor(y[ix], dtype=torch.float32))
            sampler.opt.zero_grad()
            loss.backward()
            sampler.opt.step()
    sampler.fitted = sampler.total
    sampler.bce = loss.item()
    sampler.recompute()
    x = s[:, 1:]
    mu, sd = x.mean(0), np.maximum(x.std(0), 1e-5)
    test_x = np.column_stack([((v[:, 1:]-mu)/sd).clip(-8, 8), np.eye(20)[vt], np.eye(5)[vf]])
    with torch.no_grad():
        pred = sampler.net(torch.tensor(test_x, dtype=torch.float32)).flatten().sigmoid().numpy()
    # Smoothed task/family frequency and global frequency are training-only controls.
    group = t*5 + f
    freq = (np.bincount(group, weights=y, minlength=100) + 16*y.mean()) / (64+16)
    report = dict(model_sha256=digest(BASE), train_failures=int(y.sum()), train_n=len(y),
                  risk=rates(vy, pred), group=rates(vy, freq[vt*5+vf]),
                  constant_brier=float(np.mean((vy-y.mean())**2)),
                  q_max_min=float(sampler.q.max()/sampler.q.min()))
    torch.save(dict(runtime=(str(ROOT), mujoco.__version__, np.__version__), sampler=sampler.state_dict(), mean=mu, sd=sd, tasks=TASKS,
                    train_hashes=[digest(ROOT/"banks"/f"{task}_train.npz") for task in TASKS],
                    model_sha256=digest(BASE)), ROOT/"risk.pt")
    (ROOT/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)


if __name__ == "__main__":
    fit()
