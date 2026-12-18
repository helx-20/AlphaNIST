"""Initial within-cell AUC, checked against aggregate first and tick 10."""
import json
import numpy as np
from pathlib import Path
from frozen_rollout import ROOT
from scale_landmarks import analyze

def main():
    rows=json.loads(Path("extended_results.json").read_text())["rows"]
    with np.load(ROOT/"scale_400000_731.npz") as z:
        e,t,y=(z[k] for k in ("episode","tick","label"))
    assert np.array_equal(e[t==0],np.arange(20000))
    result=[]
    for r in rows[-6:]:
        size,seed=r["size"],r["seed"]
        with np.load(ROOT/"loss_curve"/f"{size}_{seed}.npz") as z:
            p=z["score"]
        m=t==10
        assert analyze(p[m],y[m],e[m]//200)==r["fixed"]["10"]
        m=t==0
        a=analyze(p[m],y[m],e[m]//200)
        assert abs(a["auc"]-r["auc"]["first"])<1e-9
        result.append(dict(size=size,seed=seed,**a))
        print(size,seed,a["auc"],a["cell_auc"],a["cells"],a["pairs"])
    Path("curve_initial.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
