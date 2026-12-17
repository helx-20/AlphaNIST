"""Verify exact finite-bank reweighting and compare to diagnostic evaluation design."""
import json
from pathlib import Path
import torch
import numpy as np
from state_reset import distribution
from frozen_fit import dataset
from frozen_rollout import ROOT, digest


def main():
    path=ROOT/"state_q.npz"
    z=np.load(path)
    q=z["q"]
    assert np.array_equal(q,distribution(z["score"]))
    m=len(q)
    w=1/(m*q)
    assert np.allclose(q*w,1/m,atol=1e-15,rtol=0)
    run=Path("runs/warm-state")
    cfg=json.loads((run/"config.json").read_text())
    assert cfg["q_sha"]==digest(path)
    saved=torch.load(run/"sampler.pt",weights_only=False,map_location="cpu")
    assert np.array_equal(saved["q"],q)
    s,t,f,_=dataset("train")
    _,et,ef,_=dataset("eval")
    mass=np.bincount(t*5+f,weights=q)
    corrected=np.bincount(t*5+f,weights=q*w)
    target=np.bincount(et*5+ef)/len(et)
    assert len(target)==100 and np.allclose(corrected,target,rtol=0,atol=1e-14)
    result=dict(entries=m,cells=len(target),q_sha=cfg["q_sha"],
                min_cell_mass=float(mass.min()),max_cell_mass=float(mass.max()),
                max_corrected_cell_error=float(abs(corrected-target).max()),
                max_corrected_train_mean_error=float(abs((q*w)@s-s.mean(0)).max()),
                theoretical_reset_ess_fraction=float(1/np.dot(q,w*w)))
    print(result)
    Path("reset_audit.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
