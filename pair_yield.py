"""Retrospective task-local ranks. Both child suffixes count towards cost."""
import json
from pathlib import Path
import numpy as np
from pair_report import ROOT,TASKS,TICKS


def moments(y,cell):
    # Mean p^2 via independent children. For squared group means, use
    # cross-products across different pairs to remove finite-pair noise.
    keep=np.bincount(cell)[cell]>1
    cell=np.unique(cell[keep],return_inverse=True)[1]
    y=y[keep]
    q=y.mean(1)
    second=y.prod(1).mean()
    def within(c):
        n=np.bincount(c)
        assert n.min()>1
        sq=(np.bincount(c,q)**2-np.bincount(c,q*q))/(n-1)
        return float(second-sq.sum()/len(q))
    total=within(np.zeros_like(cell))
    local=within(cell)
    return dict(excluded=int((~keep).sum()),cells=int(cell.max()+1),q=float(q.mean()),double=float(second),total=total,within=local,
                share=local/total if total>0 else None,min_cell=int(np.bincount(cell).min()))


def main():
    ref=json.loads(Path("pair_task.json").read_text())
    result=[]
    for i,t in enumerate(TICKS):
        groups=[]
        for j,task in enumerate(TASKS):
            with np.load(ROOT/"pairs"/f"{20*i+j}.npz") as z:
                assert z["task"]==task and z["tick"]==t
                # curve_report verifies the 5 contiguous blocks of 200 per task.
                order=np.argsort(-z["score"],kind="stable")
                groups.append((z["out"][order],5*j+z["rows"][order]//200))
        out,c=map(np.concatenate,zip(*groups))
        stats={k:moments(y,c) for k,y in dict(any=1-out[:,:,0],safety=out[:,:,1],timeout=out[:,:,2]).items()}
        bins=[]
        for lo,hi in [(0,10),(0,1),(1,5),(5,10),(10,25),(25,50),(50,100)]:
            o=np.concatenate([a[len(a)*lo//100:len(a)*hi//100] for a,_ in groups])
            steps=int((o[:,:,3]-t).sum())
            mix=o[:,:,0].sum(1)==1
            both=int((o[:,:,0].sum(1)==0).sum())
            failed=int((1-o[:,:,0]).sum())
            assert failed==mix.sum()+2*both
            counts=o[mix,:,1:3].sum((0,1))
            assert counts.sum()==mix.sum()
            if hi==10 and lo==0:
                assert both==ref[i]["by_task"]["both_fail"]
                assert int(mix.sum())==ref[i]["by_task"]["discordant"]
            bins.append(dict(rank=[lo,hi],pairs=len(o),steps=steps,mixed=int(mix.sum()),
                             both_fail=both,failed=failed,failed_per10k=1e4*failed/steps,
                             safety=int(counts[0]),timeout=int(counts[1]),per10k=float(1e4*mix.sum()/steps)))
        result.append(dict(tick=t,moments=stats,bins=bins))
        print(t,stats.get('any'),[(b['mixed'],b['safety'],round(b['per10k'],2)) for b in bins])
    Path("pair_yield.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
