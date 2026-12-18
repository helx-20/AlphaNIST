"""Disjoint frozen-policy state data. One job per task and shard."""
import os
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import mujoco
from assembly_policy.sim.tasks import resolve_tasks

TASKS = resolve_tasks("all20")
KEYS = ("tcp_p","tcp_R","part_p","part_q","finger","proprio")


def unpack(policy,task_id,x):
    import torch
    p,r,a,b,f,h = x.split([3,9,3,4,2,150],1)
    ids = torch.full((len(x),),task_id,device=x.device,dtype=torch.long)
    return torch.cat((policy.pts(ids,p,r.reshape(-1,3,3),a,b,f),h),1)


def run(mode,idx,root,smoke=False):
    assert 0 <= idx < 1340
    j,i = idx % 20,idx // 20
    task = TASKS[j]
    split = "train" if i<32 or i>=34 else ("diag" if i==32 else "valid")
    n = 2 if smoke else (200 if i in (32,33) else (128 if i==66 else 121))
    namespace = ("smoke" if smoke else "scale400_v1")+f"_{i}"
    seed = (62000000 if smoke else 61000000)+idx
    d = Path(root)/("smoke" if smoke else "data")/str(idx)
    d.mkdir(parents=True,exist_ok=True)
    bank = d/f"{task}_{split}.npz"
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK",4))
    if mode=="bank":
        from scripts.build_banks import build,EnvConfig,row_hashes
        assert mujoco.__version__=="3.12.0" and np.__version__=="1.26.4"
        os.environ["BANK_NAMESPACE"] = namespace
        if not bank.exists():
            tmp=d/"partial"
            tmp.mkdir(exist_ok=True)
            with Pool(min(threads,5*n)) as pool:
                build(task,split,n,pool,28,tmp,EnvConfig.fine_families)
            meta=bank.with_suffix(".json")
            (tmp/meta.name).replace(meta)
            (tmp/bank.name).replace(bank)
        assert len(row_hashes(np.load(bank)["states"]))==5*n
        return
    assert mode=="roll" and mujoco.__version__=="3.17.0" and np.__version__=="2.1.2"
    import torch
    from frozen_rollout import TorchPolicy,BASE,digest,verify,roll
    verify(BASE)
    dest=d/"steps.npz"
    states=np.load(bank)["states"]
    assert len(states)==5*n
    if dest.exists():
        z=np.load(dest)
        assert z["model"]==digest(BASE) and z["bank"]==digest(bank) and z["seed"]==seed
        return
    policy=TorchPolicy(BASE,[task])
    assert int(policy.remap[0])==j
    chunks,episodes,ticks=[],[],[]
    def record(rows,t,obs,pts,action):
        x=np.concatenate([obs[k].reshape(len(rows),-1) for k in KEYS],1).astype(np.float32)
        if t==0 or smoke:
            rebuilt=unpack(policy,j,torch.from_numpy(x))
            assert torch.equal(rebuilt[:,:960],pts)
        chunks.append(x)
        episodes.append(rows.astype(np.int16))
        ticks.append(np.full(len(rows),t,np.int16))
    out=roll(policy,task,states,seed,threads,compact_record=record)
    e,t,x=map(np.concatenate,(episodes,ticks,chunks))
    assert np.array_equal(np.bincount(e),out[:,3]) and np.isfinite(x).all()
    assert x.shape==(len(e),171) and (t<out[e,3]).all()
    tmp=d/"partial.npz"
    np.savez(tmp,x=x,episode=e,tick=t,out=out,model=digest(BASE),bank=digest(bank),
             task=task,seed=seed,namespace=namespace,split=split)
    tmp.replace(dest)
    print("OK",idx,task,split,len(states),len(e),int((1-out[:,0]).sum()),flush=True)


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4:]==["smoke"])
