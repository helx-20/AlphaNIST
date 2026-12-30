"""Look for a pre-existing successful trial before classifying a recurring physical failure."""
import sys,json
from pathlib import Path
from collections import Counter
import torch
import numpy as np
from case_original import collect,read_record,verify,HOME,SEEDS,digest,SMALL,FULL,FLAGS

def inputs():
    # Comparator and official start at 84k. Follow four trajectories in the original noise.
    out=[('clockPoint85','s84plain84'),('sevenScaleCheck97','g78r3')]
    for a in range(85,100):
        k=(a+3)//4*4
        f=('clock' if a<=88 else 'seven')+f'Point{a}'
        prefix=('w' if a<=88 else 'q')+str(k)
        out.extend((f,prefix+n+str(a)) for n in ('deepbag','backdeep','holdfour','stepwise'))
    for item in ('k105stayback92','k105forcestay92','u797backdeep92','u797holdfour92','u797stepwise92'):
        out.append(('apexScaleCheck97',item))
    return out


def inspect(root,z,pairs):
    seen={}
    data=[]
    checks=[]
    for f,k in pairs:
        p=HOME/(f+'.json')
        if f not in seen:
            d=json.loads(p.read_bytes())
            verify(d)
            assert d['trials']==102400 and d['slots']==37530
            seen[f]=(d,digest(p))
        d,h=seen[f]
        assert k in d['order'] and k not in SMALL+FULL
        runs=[]
        counts=[]
        for i,seed in enumerate(SEEDS):
            row=d['records'][i]
            assert row['seed']==seed
            _,y,n,c,key=read_record(root,row,k,z['slot'][i],z['tag'][i],row['logs'][k]['gpu'],z['p'][i])
            assert key not in checks
            checks.append(key)
            runs.append(c)
            counts.append(n)
        data.append((k,np.stack(runs),np.stack(counts)))
    return data,checks,{f:x[1] for f,x in seen.items()}


def selected(z):
    g=z['slotid']
    w=np.bincount(g[(z['a']==0).any(-1)],minlength=5*8192)
    ids=np.unique(g[w[g]==0])
    assert len(ids)==13
    return ids


def summary(root):
    z,prior=collect(root)
    ids=selected(z)
    data,records,seals=inspect(root,z,inputs())
    assert not set(records).intersection(prior)
    rows=[]
    for index,u in enumerate(ids):
        take=z['slotid']==u
        lane=np.where(take)[2][0]
        obs=z['a'][take]
        fs=z['n'][take]
        states=np.stack([x[take] for k,x,_ in data])
        lengths=np.stack([x[take] for k,_,x in data])
        assert not (obs==0).any()
        fmt=lambda a,t:dict(outcomes=np.bincount(a.ravel(),minlength=5).tolist(),
                         first_contact=int(((a==1)&(t==1)).sum()),span=[int(t.min()),int(t.max())])
        rows.append(dict(id=index+1,bank=int(u//8192)+1,task=int(lane//512),tag=int(z['tag'][take][0]),
                         attempts=int(take.sum()),current=fmt(obs,fs),history=fmt(states,lengths),
                         witnessed_by=[(k,int(np.sum(a==0))) for (k,_,_),a in zip(data,states,strict=True) if (a==0).any()]))
    assert sum(x['attempts'] for x in rows)==45
    return dict(inputs=[k for k,_,_ in data],prior=prior,records=records,tables=seals,rows=rows)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(summary(Path(sys.argv[1])),sort_keys=True,allow_nan=False,indent=2))
