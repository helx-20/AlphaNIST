"""Paired bootstrap of observed slot clusters, reselecting the top decile."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from state_risk import load,digest,Risk,features
from five import TASKS


def resample(slot,score,y,length,rng,reps):
    _,cluster=np.unique(slot,return_inverse=True)
    # Descending scores. Preserve equal fractional inclusion at cutoff ties.
    _,group=np.unique(-score,return_inverse=True)
    size=cluster.max()+1
    result=[]
    for start in range(0,reps+1,64):
        b=min(64,reps+1-start)
        multiplicity=rng.multinomial(size,np.full(size,1/size),size=b)
        if not start:
            multiplicity[0]=1
        weight=multiplicity[:,cluster]
        n=weight.sum(1)
        k=np.maximum(1,np.rint(n*.1))
        counts=np.array([np.bincount(group,weights=w) for w in weight])
        remaining=k[:,None]-(np.cumsum(counts,axis=1)-counts)
        fraction=np.clip(remaining/np.maximum(counts,1),0,1)
        high=weight*fraction[:,group]
        assert np.allclose(high.sum(1),k)
        u=weight/n[:,None]
        q=.5*(u+high/k[:,None])
        result.append(np.stack([u@y,u@length,q@y,q@length],axis=1))
    return int(size),np.concatenate(result)


def report(a):
    u=1e4*a[:,0]/a[:,1]
    q=1e4*a[:,2]/a[:,3]
    return dict(uniform=u[0],top10_mix=q[0],diff=q[0]-u[0],
                diff95=np.percentile((q-u)[1:],[2.5,97.5]).tolist())


@torch.no_grad()
def main(prefix):
    torch.set_num_threads(4)
    net=Risk()
    model=load(prefix.with_suffix('.pt'))
    net.load_state_dict(model['model'])
    net.eval()
    folder=prefix.with_name(prefix.name+'-diag')
    index=json.loads((folder/'index.json').read_text())
    assert index['bank']==digest(folder/'bank.pt')==model['summary']['banks'][2]
    parts=[]
    for row in index['trials']:
        d=load(folder/f"batch-{row['seed']}.pt")
        assert row==d['row'] and row['sha']==model['summary']['sha'] and not row['excluded']
        i=d['offsets'][:-1]
        m=d['mesh'][i]
        x=features(d['policy'][i],d['tables'],m,d['poses'][i])
        parts.append(torch.stack([torch.tensor(row['slots']).double(),net(x).softmax(1)[:,1].double(),
                                  d['failed'].double(),d['offsets'].diff().double(),m.double()]))
    slot,score,y,length,m=torch.cat(parts,1).numpy()
    rng=np.random.default_rng(731)
    rows={}
    total=0
    for key,idx in zip(TASKS,(6,14,13,8,19),strict=True):
        z=m==idx
        assert z.sum()==4096
        size,a=resample(slot[z],score[z],y[z],length[z],rng,5000)
        rows[key]=dict(slots=size,**report(a))
        total=total+a
    rows['all']=report(total)
    print(json.dumps(rows,indent=2,allow_nan=False))


if __name__=='__main__':
    main(Path(sys.argv[1]))
