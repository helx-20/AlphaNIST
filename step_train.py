"""Continue shared PPO with uniform resets and one candidate selection per episode."""
import json
from pathlib import Path
from warm import WarmTrainer, parse, ROOT, digest
from action_choice import ActionChoice


def main():
    run=Path("runs/warm-step")
    if run.exists():
        raise FileExistsError(run)
    args=parse(["--run-dir",str(run),"--sampler","uniform","--tasks","all20",
                "--bank-dir",str((ROOT/"banks").resolve()),"--full-clock","--device","cuda",
                "--nthread","36","--lr","1e-5","--action-rate-start","0","--envs","256",
                "--iters","40","--no-eval","--save-every","10","--keep-every","20"])
    tr=WarmTrainer(args)
    try:
        tr.action_choice=ActionChoice(args.envs,tr.dev)
        tr.args.update(step_model=digest(ROOT/"step.pt"), candidates=8, max_interventions=1,
                       floor=.2, threshold=tr.action_choice.threshold)
        (run/"config.json").write_text(json.dumps(tr.args,indent=2))
        tr.train()
    finally:
        tr.env.close()


if __name__=="__main__":
    main()
