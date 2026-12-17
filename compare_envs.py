"""Reproduce the simulator diagnostic for the released model only."""
from pathlib import Path
import json
import numpy as np
from frozen_rollout import TASKS, BASE, digest

result = {}
for name in TASKS:
    files = [np.load(Path(d)/"base"/(name+"_eval.npz")) for d in ("frozen","frozen317")]
    assert all(files[0][k] == files[1][k] for k in ("bank","model","seed"))
    assert files[0]["model"] == digest(BASE)
    result[name] = {key:dict(zip(("success","safety","timeout"),map(int,z["outcomes"][:,:3].sum(0))))
                    for key,z in zip(("3.12.0+1.26.4","3.17.0+2.1.2"), files)}
Path("environment_comparison.json").write_text(json.dumps(result,indent=2)+"\n")
