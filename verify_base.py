from pathlib import Path
from frozen_rollout import BASE, verify, digest
import shutil

if __name__ == "__main__":
    for p in sorted(Path("weights").glob("*.pt")):
        if p.stat().st_size != 11252222:
            continue
        try:
            state = verify(p)
        except ValueError:
            continue
        if p != BASE:
            shutil.copyfile(p, BASE)
        print(digest(BASE), list(state), state.get("it"), list(state["model"])[:7])
        print({k:v for k,v in state["args"].items() if k in ("n_part","n_fix","n_grip","tasks","env","lr","min_std","max_std","action_rate_coef","gamma","fine_sdf_initpoints","cost_coef","action_scale_joints","fine_families")})
        break
    else:
        raise SystemExit("Missing or invalid checkpoint")
