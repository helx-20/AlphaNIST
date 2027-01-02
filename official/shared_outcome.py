"""Which failures recur after changing training data? Descriptive diagnostics at held-out initial states."""
import json,sys
from pathlib import Path
import numpy as np
import torch
import native_panel,ranked_panel,forty_panel
from native_panel import TASKS,digest,released


def repeat(event,idx):
    """Condition on origin success before calling, average over other arm and eligible other trials."""
    assert event.ndim==2 and idx.ndim==1 and len(idx)==len(event) and event.dtype==bool
    y=event.astype(np.int64)
    k=y.shape[1]
    assert k>=2
    _,inv,n=np.unique(idx,return_inverse=True,return_counts=True)
    tall=np.zeros((len(n),k),dtype=np.int64)
    np.add.at(tall,inv,y)
    group=tall[inv]
    per=n[inv]
    eligible=(per>1)&(per<len(idx))
    # The donor is another arm. Match the current trial, a different trial in
    # this slot, or a trial at another slot in the same task and bank.
    hits=y[eligible]
    count=hits.sum(1)
    inside=group[eligible]-hits
    outside=y.sum(0)-group[eligible]
    def across(donor,den):
        val=count*donor.sum(1)-(hits*donor).sum(1)
        return float((val/den).sum())
    z=np.array([len(idx),eligible.sum(),y.sum(),hits.sum(),hits.sum()*(k-1),
                across(hits,1),across(inside,per[eligible]-1),across(outside,len(idx)-per[eligible])])
    assert np.isfinite(z).all() and (z[5:]>=0).all() and (z[5:]<=z[4]+1.e-7).all()
    return z


def tally(a,idx):
    x=a[...,0]
    y=a[...,1:]
    k=y.shape[-1]
    assert k>=2 and x.shape==idx.shape and a.ndim==4
    assert np.isin(a,range(4)).all()
    old=(x!=0)
    bad=(y!=0)
    force=(y==1)
    def histogram(e):
        return [np.bincount(e.sum(-1)[old==i],minlength=k+1).tolist() for i in (0,1)]
    def matched(e):
        v=sum((repeat(e[b,t][~old[b,t]],idx[b,t][~old[b,t]])
               for b in range(idx.shape[0]) for t in range(idx.shape[1])),np.zeros(8))
        return dict(zip(('trials','eligible','events','matched','pairs','same','slot','other'),
                        [int(z) if i<6 else float(z) for i,z in enumerate(v)],strict=True))
    h=histogram(bad)
    f=histogram(force)
    loss=(~old[...,None]&bad).sum((0,1,2))
    save=(old[...,None]&~bad).sum((0,1,2))
    net=save-loss
    assert sum(h[1])==int(old.sum()) and sum(h[0])==int((~old).sum())
    assert h[0]@np.arange(k+1)==loss.sum() and h[1]@np.arange(k,-1,-1)==save.sum()
    assert np.array_equal(net,old.sum()-bad.sum((0,1,2)))
    return dict(start_fail=int(old.sum()),lost=loss.tolist(),saved=save.tolist(),net=net.tolist(),
                failures=h,force=f,recurrence=matched(bad),pressure=matched(force))


def analyze(y,idx):
    d=tally(y,idx)
    tasks={s:tally(y[:,i:i+1],idx[:,i:i+1]) for i,s in enumerate(TASKS)}
    for f in ('net','lost','saved','force','failures'):
        assert np.array_equal(sum(np.array(t[f]) for t in tasks.values()),d[f])
    for f in ('pressure','recurrence'):
        for metric,num in d[f].items():
            assert abs(sum(t[f][metric] for t in tasks.values())-num)<1.e-8
    return dict(**d,tasks=tasks)


def build(root,a,six=False):
    assert a in (114,115,120)
    arms=list(native_panel.ARMS)
    if a>114 and six!='four':
        arms+=list(ranked_panel.ARMS)
        if six:
            arms=[v for v in arms if v not in ('gqna','gqza')]
            assert len(arms)==6
    ref,proof,raw=None,{},{}
    def add(p,y,old,col,v):
        if p not in raw: raw[p]=[y[...,old]]
        assert np.array_equal(raw[p][0],y[...,old])
        assert len(raw[p])==1+arms.index(v)
        raw[p].append(y[...,col])
    for v in arms:
        main=v in native_panel.ARMS
        panel=native_panel if main else ranked_panel
        d,s,y=panel.panel(root,v,a)
        file=Path(f'point140{v}{a}.json' if main else f'widePoint97{v}{a}.json')
        assert d==released(file)
        proof[file.name]=digest(file)
        if ref is None: ref=s
        assert np.array_equal(s,ref)
        add('n',y,0,2,v)
        add('h',y,1,3,v)
        if a>114:
            d,s,y=forty_panel.panel(root,v,a)
            file=Path(f'fortyPoint140{v}{a}.json')
            assert d==released(file) and np.array_equal(s,ref)
            proof[file.name]=digest(file)
            add('f',y,1,2,v)
    rows={p:analyze(np.stack(m,-1),ref) for p,m in raw.items()}
    for p,r in rows.items():
        assert r['start_fail']=={'n':567,'h':262,'f':252}[p] and sum(map(sum,r['failures']))==102400
    return dict(age=a,arms=arms,proof=proof,rows=rows)


if __name__=='__main__':
    torch.set_num_threads(2)
    assert sys.argv[3:] in ([],['six'],['four'])
    print(json.dumps(build(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3] if len(sys.argv)==4 else False),indent=2,allow_nan=False))
