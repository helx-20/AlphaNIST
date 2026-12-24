"""Recheck reset laws, stage boundaries and independent path replay in a generated verifier."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from share_spec import PLAN,SHARES,TABLE,RATIO,SCREEN,CONTROL,ORDER,identify
from state_risk import digest,load
from target_training import fingerprint
from pool_catalog import SIZE,WIDTH,location


def events(lines,method,first):
    assert method in TABLE
    rows=[s for s in lines if s.startswith('SHARE_SCHEDULE ')]
    expected=[]
    if method in SHARES:
        expected=[' '.join(map(str,['SHARE_SCHEDULE',seed,*SHARES[method]])) for seed in (first,first+1)]
    assert sorted(rows)==sorted(expected)


def verify_laws(method,tasks,tables,scores,draws):
    """Build every proposal independently from the CPU score archive, without score_table."""
    assert tasks.shape==(SIZE,) and np.array_equal(np.unique(tasks),np.arange(5))
    assert tables.dtype==np.float64 and tables.shape[1:]==(SIZE,)
    assert draws.shape==(2,len(tables)) and draws.dtype==np.int64 and draws.min()>0
    p=.2/np.bincount(tasks,minlength=5)[tasks]
    law=SHARES.get(method)
    if method==CONTROL:
        assert len(tables)==1 and not scores
        law=(0.,)
    if method in SHARES:
        assert len(scores)==len(tables)==len(law)
    if method==ORDER[0]:
        assert len(tables) in (3,18) and not scores
        law=[None]*len(tables)
    assert method in TABLE and len(law)==len(tables)
    rows=[]
    for j,(q,alpha) in enumerate(zip(tables,law,strict=True)):
        assert abs(q.sum()-1)<1.e-10 and q.min()>=.5/SIZE and (p/q).max()*4/3<2.8
        if method in SHARES:
            risk=scores[j]
            assert risk.dtype==np.float64 and risk.shape==(SIZE,)
            assert np.isfinite(risk).all() and 0<=risk.min()<=risk.max()<=1 and risk.sum()>0
            expected=(1-alpha)/SIZE+alpha*risk/risk.sum()
            np.testing.assert_allclose(q,expected,rtol=2.e-14,atol=0)
        if method==CONTROL:
            assert np.all(q==1./SIZE)
        ratio=torch.from_numpy((p/q).astype(np.float32))
        row=dict(version=j,alpha=alpha,draws=draws[:,j].tolist(),
                 table=fingerprint([torch.from_numpy(p),torch.from_numpy(q)]),
                 ratio=fingerprint([ratio]),tv_uniform=float(np.abs(q-1./SIZE).sum()/2),
                 min_ratio=float(ratio.min()),max_ratio=float(ratio.max()),
                 by_task=np.bincount(tasks,weights=q,minlength=5).tolist())
        if j==0:
            assert row['table']==TABLE[method] and row['ratio']==RATIO[method]
        rows.append(row)
    fraction=None if method==ORDER[0] else float(np.average(law,weights=draws.sum(0)))
    return dict(plan=PLAN,rows=rows,draws=int(draws.sum()),draw_weighted_share=fraction)


def run(root,trial):
    from global_audit import run as original
    m=trial.name
    s=trial.first
    n=trial.updates
    assert identify(m,s,n)==trial.stem and trial.arm=='control' and trial.seeds==(s,s+1)
    events(Path(trial.stem+'.log').read_text().splitlines(),m,s)
    report=original(root,trial)
    assert report['reference']['table']==TABLE[m] and not report['solver_faults']
    assert report['total']['steps']==n*WIDTH*32*2
    folder=trial.folder(root/'target20')
    scores=[]
    if m in SHARES:
        scores.append(load(location(root)/'reference.pt')['scores'].numpy())
        for t,row in zip(([512,1024] if n==36 else [64000,128000]),report['refresh'],strict=True):
            f=folder/f'risk-{t}.pt'
            assert digest(f)==row['sha']
            scores.append(load(f)['scores'].numpy())
    counts=[]
    for i,r in enumerate(report['ranks']):
        path=folder/f"control-{s+i}.pt"
        assert digest(path)==r['record']
        raw=load(path)
        tab=raw['draw_summary']['versions'].numpy()
        task=raw['slots']['cells'].numpy()%5
        if i==0:
            tables=tab.copy()
            tasks=task.copy()
        else:
            assert np.array_equal(tab,tables) and np.array_equal(task,tasks)
        assert np.cumsum(r['stage_draws']).tolist()==[*r['versions'],r['total_draws']]
        counts.append(r['stage_draws'])
        del raw,tab
    assert len(counts)==2
    report['mixture']=verify_laws(m,tasks,tables,scores,np.array(counts,dtype=np.int64))
    assert report['mixture']['draws']==sum(report['total']['draws'])
    return report


def pair(root,method,s,n):
    from share_pair import paired
    assert method in ORDER and (s not in SCREEN or method in SHARES)
    identify(method,s,n)
    result=paired(root,Path('.'),method,s,n)
    for name in (CONTROL,method):
        stem=f'Search{name.capitalize()}S{s}U{n}'
        d=json.loads(Path(stem+'.json').read_bytes())
        assert d['reference']['table']==TABLE[name]
        if name==CONTROL and s in SCREEN:
            assert 'mixture' not in d and name=='flatplain'
        else:
            assert d['mixture']['plan']==PLAN
            assert d['mixture']['rows'][0]['ratio']==RATIO[name]
    return dict(result,plan=PLAN)


if __name__=='__main__':
    cmd,root,m,s,n=sys.argv[1:]
    torch.set_num_threads(4)
    assert cmd in ('audit','pair')
    if cmd=='audit':
        from search_trial import Trial
        d=run(Path(root),Trial(m,int(s),int(n)))
    else:
        d=pair(Path(root),m,int(s),int(n))
    print(json.dumps(d,allow_nan=False,indent=2))
