"""Two independent closed-loop suffixes at fixed ticks of fresh nominal rollouts."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from branch import FIELDS,observe
from frozen_rollout import BASE,ROOT,TASKS,TorchPolicy,verify,digest,compact,BatchedAssemblyEnv,env_config
from step_model import StepRisk

TICKS=(0,10,20,40,80)


@torch.inference_mode()
def run(idx):
    assert 0<=idx<100
    j=idx%20
    tick=TICKS[idx//20]
    task=TASKS[j]
    bank=Path(f"shards/data/{640+j}/{task}_diag.npz")
    manifest=Path("scale_manifest.json")
    by={r["idx"]:r for r in json.loads(manifest.read_text())}
    assert digest(bank)==by[640+j]["bank"]
    verify(BASE)
    policy=TorchPolicy(BASE,[task])
    checkpoint=ROOT/"scale_400000_731.pt"
    ck=torch.load(checkpoint,map_location="cpu",weights_only=True)
    assert ck["nominal"]==digest(BASE) and ck["manifest"]==digest(manifest)
    net=StepRisk(1110)
    net.load_state_dict(ck["model"])
    net.eval()
    dest=ROOT/"pairs"/f"{idx}.npz"
    dest.parent.mkdir(exist_ok=True)
    cfg=env_config(policy.args,28)
    env=BatchedAssemblyEnv([task],np.zeros(1000,int),cfg)
    rows=np.arange(1000)
    seed=71000000+j
    child_seed=72000000+idx
    try:
        env.set_states(rows,np.load(bank)["states"])
        noise=torch.randn((tick,1000,8),generator=torch.Generator().manual_seed(seed)) if tick else None
        for t in range(tick):
            _,dist=observe(policy,env)
            _,done,_=env.step((dist.mean+dist.stddev*noise[t,rows]).numpy())
            if done.any():
                rows=rows[~done]
                if not len(rows):
                    break
                compact(env,~done)
        n=len(rows)
        out=np.zeros((2*n,4),dtype=np.int32)
        score=np.empty(n,np.float32)
        # columns: raw max gap, clipped joint target max gap (rad), grip latch mismatch,
        # TCP gap after one step (mm), TCP gap after five (if both still running).
        gaps=np.full((n,5),np.nan)
        if n:
            assert (env.t==tick).all()
            for k in FIELDS:
                setattr(env,k,np.repeat(getattr(env,k),2,axis=0))
            env.N=2*n
            active=np.arange(2*n)
            gen=torch.Generator().manual_seed(child_seed)
            for offset in range(env.horizon-tick):
                x,d=observe(policy,env)
                a=(d.mean+d.stddev*torch.randn(d.mean.shape,generator=gen)).numpy()
                if offset==0:
                    assert torch.equal(x[::2],x[1::2]) and torch.equal(d.mean[::2],d.mean[1::2])
                    score=net.score(x[::2]).numpy()
                    q=env.state[:,env.sq]
                    target=np.clip(q+np.asarray(cfg.action_scale_joints)*a[:,:7],env.jlo,env.jhi)
                    gaps[:,0]=abs(a[::2]-a[1::2]).max(1)
                    gaps[:,1]=abs(target[::2]-target[1::2]).max(1)
                _,done,info=env.step(a)
                if offset==0:
                    gaps[:,2]=env.grip_cmd[::2]!=env.grip_cmd[1::2]
                if offset in (0,4):
                    xyz=np.full((2*n,3),np.nan)
                    alive=~done
                    if alive.any():
                        xyz[active[alive]]=env.models[0].fk.forward(env.state[alive][:,env.sq])["tcp_p"]
                    gaps[:,3+int(offset==4)]=1000*np.linalg.norm(xyz[::2]-xyz[1::2],axis=1)
                if done.any():
                    out[active[done],:3]=np.stack([info[k][done] for k in ("success","safety","timeout")],1)
                    out[active[done],3]=tick+offset+1
                    active=active[~done]
                    if not len(active):
                        break
                    compact(env,~done)
        assert np.all(out[:,:3].sum(1)==1) and np.all(out[:,3]>tick)
        assert np.isfinite(score).all() and np.isfinite(gaps[:,:3]).all()
        tmp=dest.with_suffix(".tmp.npz")
        np.savez(tmp,rows=rows,score=score,gaps=gaps,out=out.reshape(n,2,4),task=task,
                 tick=tick,seed=seed,child_seed=child_seed,model=digest(BASE),risk=digest(checkpoint))
        tmp.replace(dest)
        print("OK",idx,task,tick,n,int(np.count_nonzero(out[::2,0]!=out[1::2,0])))
    finally:
        env.close()


if __name__=="__main__":
    run(int(sys.argv[1]))
