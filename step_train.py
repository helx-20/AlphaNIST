"""Continue shared PPO with uniform resets and one candidate selection per episode."""
import json
import argparse
import numpy as np
import torch
from pathlib import Path
from warm import WarmTrainer, parse, ROOT, digest
from action_choice import ActionChoice


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--sharp",action="store_true")
    sharp=ap.parse_args().sharp
    run=Path("runs/warm-sharp" if sharp else "runs/warm-step")
    if run.exists():
        raise FileExistsError(run)
    args=parse(["--run-dir",str(run),"--sampler","uniform","--tasks","all20",
                "--bank-dir",str((ROOT/"banks").resolve()),"--full-clock","--device","cuda",
                "--nthread","36","--lr","1e-5","--action-rate-start","0","--envs","256",
                "--iters","40","--no-eval","--save-every","10","--keep-every","20"])
    tr=WarmTrainer(args)
    try:
        tr.action_choice=ActionChoice(args.envs,tr.dev,36. if sharp else None)
        tr.args.update(step_model=digest(ROOT/"step.pt"), candidates=8, max_interventions=1,
                       beta=tr.action_choice.beta, floor=.2, threshold=tr.action_choice.threshold)
        (run/"config.json").write_text(json.dumps(tr.args,indent=2))
        tr.train()
        if sharp:
            np.save(run/"choices.npy",torch.stack(tr.action_choice.events).numpy())
    finally:
        tr.env.close()


if __name__=="__main__":
    main()
