"""Verify exact action/value parity and proposal binding without training."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from warm import WarmTrainer, parse, ROOT, BASE, TASKS
from assembly_policy.evaluate import TorchPolicy


def main():
    policy = TorchPolicy(BASE, TASKS)
    for mode in ("risk_iw", "beta"):
        with tempfile.TemporaryDirectory() as out:
            a = parse(["--run-dir",out,"--bank-dir",str(ROOT/"banks"),"--device","cpu",
                       "--lr","1e-5","--nthread","1","--envs","16","--full-clock",
                       "--action-rate-start","0","--sampler",mode])
            tr = WarmTrainer(a)
            try:
                ob = tr._obs(tr.env.observe())
                policy.deterministic = True
                with torch.no_grad():
                    act = tr.model.dist(tr._points(ob), ob["prop"]).mean.numpy()
                np.testing.assert_allclose(policy(tr.env), act, atol=1e-6)
                if tr.risk:
                    old = tr.sampler.q.copy()
                    tr.sampler.update(np.zeros(129, int), np.ones(129, bool))
                    tr.sampler.refresh()
                    np.testing.assert_array_equal(old, tr.sampler.q)
                    np.testing.assert_allclose(tr.env.iw, 1 / (len(old)*old[tr.env.entry]))
                assert Path(out, "model_000000.pt").exists()
            finally:
                tr.env.close()


if __name__ == "__main__":
    main()
