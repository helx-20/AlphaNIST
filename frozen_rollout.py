"""One first-terminal label per reset. Same noise by task, row and step across policies."""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from assembly_policy.evaluate import TorchPolicy, env_config
from assembly_policy.sim.tasks import resolve_tasks
from assembly_policy.sim.env import BatchedAssemblyEnv

TASKS = resolve_tasks("all20")
import os
ROOT = Path(os.environ.get("ROLLOUT_ROOT", "frozen"))
BASE = Path("weights/baseline.pt")
BLOB = "e20120f058ea7f25efe3c150c3313ef6b804136f"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path):
    raw = path.read_bytes()
    if hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() != BLOB:
        raise ValueError("Not the pinned 12500 checkpoint")
    return torch.load(path, map_location="cpu", weights_only=True)


def compact(env, keep):
    for attr in ("task", "state", "prev_action", "grip_cmd", "hist", "t"):
        setattr(env, attr, getattr(env, attr)[keep])
    env.N = int(keep.sum())


@torch.inference_mode()
def roll(policy, task, states, seed, threads, record=None, gate=None, compact_record=None, unstable=None):
    n = len(states)
    cfg = env_config(policy.args, threads)
    env = BatchedAssemblyEnv([task], np.zeros(n, dtype=int), cfg)
    rows = np.arange(n)
    env.set_states(rows, states)
    labels = np.zeros((n, 4), dtype=np.int32)
    noise = torch.randn((env.horizon, n, 8), generator=torch.Generator().manual_seed(seed))
    try:
        for t in range(env.horizon):
            obs = env.observe()
            def f(key):
                return torch.as_tensor(obs[key], dtype=torch.float32)
            pts = policy.pts(policy.remap[obs["task"]], f("tcp_p"), f("tcp_R"), f("part_p"), f("part_q"), f("finger"))
            d = policy.model.dist(pts, f("proprio"))
            action = d.mean + noise[t, rows] * d.stddev
            if gate is not None:
                action = gate(rows,pts,f("proprio"),action,noise[t,rows])
            if record is not None:
                record(rows,t,pts,f("proprio"),torch.from_numpy(action.numpy()))
            if compact_record is not None:
                compact_record(rows, t, obs, pts, action)
            _, done, info = env.step(action.numpy())
            if done.any():
                ix = rows[done]
                if unstable is not None:
                    unstable[ix] = info["unstable"][done]
                labels[ix, :3] = np.stack([info[k][done] for k in ("success", "safety", "timeout")], axis=1)
                labels[ix, 3] = t + 1
                rows = rows[~done]
                if not len(rows):
                    break
                compact(env, ~done)
    finally:
        env.close()
    assert (labels[:, :3].sum(1) == 1).all() and (labels[:, 3] > 0).all()
    return labels


def collect(task, split, mode, threads):
    arm = mode.removesuffix("_gate")
    path = BASE if mode == "base" else Path("runs") / ("warm-" + arm) / "model_000040.pt"
    if mode == "base":
        state = verify(path)
    else:
        if split != "eval":
            raise ValueError("Only collect training labels from frozen baseline")
        state = torch.load(path, map_location="cpu", weights_only=True)
    bank = ROOT / "banks" / f"{task}_{split}.npz"
    out = ROOT / mode / bank.name
    out.parent.mkdir(parents=True, exist_ok=True)
    seed = 20261217 + TASKS.index(task) + (100 if split == "eval" else 0)
    if out.exists():
        prev = np.load(out)
        assert prev["bank"] == digest(bank) and prev["model"] == digest(path) and prev["seed"] == seed
        return
    started = time.time()
    policy = TorchPolicy(path, [task])
    assert resolve_tasks(policy.args["tasks"]) == TASKS
    policy.model.requires_grad_(False)
    for key, value in policy.model.state_dict().items():
        if not key.startswith("critic."):
            assert torch.equal(value, state["model"][key]), key
    data = np.load(bank)
    gate = None
    extra = {}
    if mode.endswith("_gate"):
        from action_choice import load_net
        step, tau = load_net("cpu")
        nominal = TorchPolicy(BASE,[task])
        specialist = policy
        policy = nominal
        assert state["args"]["step_model"] == digest(ROOT/"step.pt")
        assert state["args"]["threshold"] == tau
        calls = np.zeros(len(data["states"]),dtype=int)
        def gate(ids,pts,prop,action,noise):
            high = step.score(torch.cat((pts,prop,action),1)) >= tau
            calls[ids] += high.numpy()
            alt = specialist.model.dist(pts,prop)
            return torch.where(high[:,None],alt.mean+noise*alt.stddev,action)
        extra = dict(calls=calls, threshold=tau, step_model=state["args"]["step_model"])
    result = roll(policy, task, data["states"], seed, threads, gate=gate)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, outcomes=result, seed=seed, family=data["family"], bank=digest(bank), model=digest(path), **extra)
    tmp.replace(out)
    print(task, split, result[:, :3].sum(0).tolist(), round(time.time()-started, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["base", "beta", "risk_iw", "uniform", "step", "step_gate", "sharp", "sharp_gate", "state"])
    ap.add_argument("split", choices=["train", "eval"])
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--threads", default=6, type=int)
    a = ap.parse_args()
    collect(a.task, a.split, a.mode, a.threads)
