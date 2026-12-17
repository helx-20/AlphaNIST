"""Check cloned states with recorded actions through every original terminal."""
import sys
import numpy as np
from branch import ROOT, TASKS, BASE, verify, digest, choose_rows, snapshots, FIELDS, K
from frozen_rollout import BatchedAssemblyEnv, compact, env_config


def check(task):
    j=TASKS.index(task)
    name=task+"_train.npz"
    data=np.load(ROOT/"banks"/name)
    src=ROOT/"steps"/name
    z=np.load(src)
    x,out=z["x"],z["outcomes"]
    rows=choose_rows(out,data["family"],np.random.default_rng(31280+j))
    if not len(rows):
        return
    branches=np.load(ROOT/"branches"/name)
    assert branches["source"]==digest(src)
    env=BatchedAssemblyEnv([task],np.zeros(len(rows),int),env_config(verify(BASE)["args"],3))
    try:
        lookup=np.full((len(out),env.horizon),-1,int)
        lookup[z["episode"],z["step"]]=np.arange(len(x))
        p=snapshots(env,data,rows,x,lookup,out)
        for field in FIELDS:
            setattr(env,field,getattr(env,field)[::K].copy())
        env.N=len(p)
        assert np.array_equal(p,branches["parent"]) and np.array_equal(env.t,branches["tick"])
        n=len(p)
        while len(p):
            ids=lookup[p,env.t]
            assert (ids>=0).all()
            assert np.array_equal(env.observe()["proprio"],x[ids,960:1110])
            _,done,info=env.step(x[ids,-8:])
            assert np.array_equal(done,env.t==out[p,3])
            for k,key in enumerate(("success","safety","timeout")):
                assert np.array_equal(info[key][done],out[p[done],k])
            p=p[~done]
            compact(env,~done)
        print(task,n,"verified",flush=True)
    finally:
        env.close()


if __name__=="__main__":
    check(sys.argv[1])
