"""Verify all first-cycle records. No observations, trajectories or gradients are exported."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from cycle_analysis import NAMES,paired
from cycle_fit import PREFIX,VER,CODE,read,path_for,fit,compare,short
from cycle_rule import METHODS,TIMES,FULL,REF,POP,MAX
from freeze_report import POLICY,NETS,LAW,RISK,sha


def check(row,pilot=False):
    t=row['at']
    assert t==TIMES[row['index']%4]
    ref=row['reference']
    n=row['eligible']
    assert ref['count']==REF and 0<=n<=POP and row['drawn']>FULL
    assert 0<ref['weight']<2.097*REF and REF<=ref['length']<=350*REF
    assert np.isfinite(ref['variance'])
    k=min(MAX,n)
    data=np.asarray(row['forks'],float).reshape(-1,8)
    use=np.asarray(row['members'],int).reshape(-1,4)
    assert len(data)==len(use) and k<=len(data)<=min(4*k,REF)
    assert ((use==0)|(use==1)).all() and (use.sum(0)==k).all() and (use.sum(1)>0).all()
    assert np.isfinite(data).all() and ((data[:,:3]%1)==0).all()
    assert ((data[:,:2]>=0)&(data[:,:2]<FULL)).all() and len(np.unique(data[:,:2]))==2*len(data)
    assert ((data[:,2]>=0)&(data[:,2]<5)).all()
    assert ((data[:,3]>0)&(data[:,3]<2.097)).all()
    assert ((data[:,4:6]%1==0)&(data[:,4:6]>=1)&(data[:,4:6]<=350-t)).all()
    assert ((data[:,7]>=1.-1.e-10)&(data[:,7]<=350-t+1.e-10)).all()
    if pilot:
        assert row['proof'] and row['proof'][0]['t']==0
        for x in row['proof']:
            assert 0<x['paths']<=REF+2*len(data) and x['full_gap']==0. and 0<=x['full_relative']<.001
    else:
        assert not row['proof']
    time=data[:,4:6].mean(1)
    g=data[:,6]
    x=[ref['length']/REF,ref['variance']/REF]
    return np.r_[x,time@use/POP,g@use/POP],data,use


def details(rows,*,head=False):
    records=[check(r,r['index']%1000>=200) for r in rows]
    mat=np.concatenate([r[1] for r in records])
    use=np.concatenate([r[2] for r in records])
    totals=np.array([r['eligible'] for r in rows])
    groups={}
    from cycle_analysis import HEAD
    for j,k in enumerate(HEAD if head else METHODS):
        y=mat[use[:,j].astype(bool)]
        task=[]
        for number in range(5):
            z=y[y[:,2]==number]
            task.append(dict(n=len(z),g=float(z[:,6].sum()),d=float(z[:,4:6].sum()/2),
                             expected=float(z[:,7].sum()),w=float(z[:,3].sum())))
        g=float(y[:,6].sum())
        d=float(y[:,4:6].sum()/2)
        assert sum(q['n'] for q in task)==len(y)==int(np.minimum(totals,MAX).sum())
        groups[k]=dict(n=len(y),d=d,g=g,efficiency=g/d if d>0 else None,
                       weight=float(y[:,3].mean()) if len(y) else None,by_task=task)
    overlaps=use.T@use
    assert len(set(np.diag(overlaps)))==1
    return dict(workers=len(rows),eligible=int(totals.sum()),min=int(totals.min()),
                max=int(totals.max()),all_chosen=int((totals<=MAX).sum()),
                empty=int((totals==0).sum()),denominator=POP*len(rows),references=REF*len(rows),
                union=len(mat),intersection=int((use.sum(1)==4).sum()),overlap=overlaps.tolist(),
                groups=groups)


def data_rows(jobs,center,pin,pilot=False,bisect=False):
    groups=defaultdict(list)
    xs=defaultdict(list)
    raw=[]
    rand=set()
    checks=[]
    start,n=(3200,4) if pilot else (3000,64)
    for i in range(start,start+n):
        name=('JudgePilot' if pilot else ('JudgeFirst' if i<3032 else 'JudgeSecond')
              if bisect else 'JudgeRun')
        root=path_for(jobs,name)
        pair=[]
        t=TIMES[i%4]
        for j in range(2):
            r,h=read(root,i,j,'judge')
            assert r['material']==center['material'][j] and r['calibration']==pin
            assert r['random'] not in rand
            rand.add(r['random'])
            groups[t].append(r)
            raw.append(dict(index=i,rank=j,sha=h))
            pair.append(check(r,pilot)[0])
            checks.extend(a['full_relative'] for a in r['proof'])
        xs[t].append(np.mean(pair,0))
    assert len(rand)==n*2 and not (rand&{r['random'] for r in center['raw']})
    assert len(groups)==4 and len(raw)==2*n
    x=np.stack([xs[t] for t in TIMES])
    assert x.shape==(4,n//4,10)
    summary={str(t):details(groups[t]) for t in TIMES}
    summary['all']=details([r for t in TIMES for r in groups[t]])
    return dict(pilot=pilot,batches=n,version=VER,source=CODE,policy=POLICY,risk=RISK,
                nets=NETS,table=LAW,fit=pin,fit_summary=short(center),raw=raw,
                max_error=max(checks) if pilot else None,desc=summary,
                statistics=None if pilot else paired(x))


if __name__=='__main__':
    jobs,pack=map(Path,sys.argv[1:3])
    mode=sys.argv[3]
    assert mode in ('pilot','formal','halves')
    torch.set_num_threads(2)
    record=torch.load(pack,map_location='cpu',weights_only=True)
    compare(fit(path_for(jobs,'CalibrateRun')),record)
    report=data_rows(jobs,record,sha(pack),mode=='pilot',mode=='halves')
    print(json.dumps(report,sort_keys=True,indent=1,allow_nan=False))
