"""Continue PPO from the verified nominal policy. One fixed risk model per round."""
import argparse
import mujoco
import json
import numpy as np
import torch

from assembly_policy.train import Trainer, parse
from assembly_policy.evaluate import env_config
from frozen_rollout import BASE, ROOT, TASKS, digest, verify
from frozen_fit import dataset


class WarmTrainer(Trainer):
    def _maybe_resume(self):
        # Called after model construction, before sampling any resets.
        runtime = (str(ROOT), mujoco.__version__, np.__version__)
        if runtime != ("frozen317", "3.17.0", "2.1.2"):
            raise RuntimeError("Source env317.sh before continuation")
        state = verify(BASE)
        assert self.tasks == TASKS and state["it"] == 12500
        assert self.ecfg == env_config(state["args"], self.a.nthread)
        for key in ("tasks", "n_part", "n_fix", "n_grip", "min_std", "max_std", "gamma",
                    "lam", "steps", "epochs", "minibatches", "clip", "ent", "action_rate_coef"):
            assert self.args[key] == state["args"][key], key
        self.model.load_state_dict(state["model"], strict=True)
        assert all(torch.equal(v.cpu(), state["model"][k]) for k, v in self.model.state_dict().items())
        assert not self.opt.state and self.it == 0
        s, t, f, outcomes = dataset("train")
        for actual, expected in zip((self.bank_S, self.bank_T, self.bank_F), (s, t, f)):
            assert np.array_equal(actual, expected)
        if self.risk:
            fitted = torch.load(ROOT / "risk.pt", weights_only=False, map_location="cpu")
            assert fitted["runtime"] == runtime
            assert fitted["model_sha256"] == digest(BASE) and fitted["tasks"] == TASKS
            assert fitted["train_hashes"] == [digest(ROOT/"banks"/f"{task}_train.npz") for task in TASKS]
            self.sampler.load_state_dict(fitted["sampler"])
            assert np.array_equal(self.sampler.sum, outcomes[:, 0])
            q = self.sampler.q.copy()
            self.sampler.recompute()
            assert np.allclose(q, self.sampler.q)
            self.sampler.fixed = True
            self.sampler.net.requires_grad_(False)
        else:
            self.sampler.update(np.arange(len(s)), outcomes[:, 0])
        assert (self.sampler.cnt == 1).all()
        self.args.update(initial_sha256=digest(BASE), initial_iteration=state["it"],
                         fresh_adam=True, fixed_risk=self.risk, initial_labels=len(s), lr_cap=1e-5)
        (self.run/"config.json").write_text(json.dumps(self.args, indent=2))
        # Round-zero artifact for independently checking equivalence to the nominal model.
        torch.save(dict(model=self.model.state_dict(), args=self.args, it=0, transitions=0),
                   self.run/"model_000000.pt")
        print("Exact nominal initialization", self.args["initial_sha256"], self.a.sampler, flush=True)

    def _set_lr(self):
        # Upstream KL controller has a 1e-5 minimum. Limit both arms to that rate.
        self.lr = min(self.lr, 1e-5)
        super()._set_lr()


def prepare(mode, device, threads):
    run = ROOT.parent / "runs" / ("warm-" + mode)
    if run.exists():
        raise FileExistsError(f"Refuse to overwrite previous arm: {run}")
    args = parse(["--run-dir", str(run), "--sampler", mode, "--tasks", "all20",
                  "--bank-dir", str((ROOT/"banks").resolve()), "--full-clock",
                  "--device", device, "--nthread", str(threads), "--lr", "1e-5",
                  "--action-rate-start", "0", "--envs", "256", "--iters", "40",
                  "--no-eval", "--save-every", "10", "--keep-every", "20"])
    return WarmTrainer(args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["beta", "risk_iw", "uniform"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=28)
    a = ap.parse_args()
    trainer = prepare(a.mode, a.device, a.threads)
    try:
        trainer.train()
    finally:
        trainer.env.close()
