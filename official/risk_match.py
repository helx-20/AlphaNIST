"""Does force history add information at equal failure history and similar predicted risk?"""
from pathlib import Path
from heapq import heappush, heappop
from statistics import NormalDist
import json,sys
import numpy as np
import torch
from force_forward import (PINS,HISTORY,collect,load_future,labels,checked,receipts,
                           fingerprint,signature,allocation,digest,probability,OLD,FORCE,WEIGHTS)

STATS=['contact','other_safety','timeout','failed']
Z=NormalDist().inv_cdf(1-.05/(2*4*len(STATS)))


def top(risk,frac=.1):
    """The whole ranked tie at the cutoff gets the same fractional inclusion."""
    assert 0<frac<1 and np.isfinite(risk).all() and risk.ndim==1 and len(risk)
    n=len(risk)*frac
    cut=np.sort(risk)[::-1][int(np.ceil(n))-1]
    tie=risk==cut
    mask=(risk>cut).astype(float)
    mask[tie]=(n-mask.sum())/tie.sum()
    assert mask.min()>=0 and mask.max()<=1 and abs(mask.sum()-n)<1e-8
    return mask


def pairs(task,a,r):
    """Greedily consume the closest pair in log risk; ties by slot IDs, not outcomes."""
    n,f,s,h=a[:,1:5].T
    assert ((0<=h)&(h<=s)&(s<=f)&(f<=n)).all()
    assert r.shape==task.shape==n.shape and (r>0).all() and (r<=1).all()
    groups={}
    for i in np.flatnonzero(s>0):
        groups.setdefault((task[i],n[i],f[i],s[i]),[]).append(int(i))
    v=h>0
    out=[]
    for group in groups.values():
        if len(group)<2 or not any(v[i] for i in group) or all(v[i] for i in group):
            continue
        ids=sorted(group,key=lambda i:(r[i],i))
        nxt=dict(zip(ids,ids[1:]+[None]))
        prev=dict(zip(ids,[None]+ids[:-1]))
        heap=[]
        def put(i,j):
            if i is not None and j is not None and v[i]!=v[j]:
                d=r[j]/r[i]
                if d<=1.10:
                    heappush(heap,(d,i,j))
        for i,j in nxt.items():
            put(i,j)
        while heap:
            dist,i,j=heappop(heap)
            if nxt.get(i)!=j:
                continue
            out.append((i,j) if v[i] else (j,i))
            l,b=prev[i],nxt[j]
            if l is not None:
                nxt[l]=b
            if b is not None:
                prev[b]=l
            del nxt[i],prev[i],nxt[j],prev[j]
            put(l,b)
    ix=np.array(out,dtype=np.int64).reshape(-1,2)
    i,j=ix.T
    assert np.unique(ix).size==ix.size and np.all(task[i]==task[j])
    assert np.array_equal(a[i,1:4],a[j,1:4]) and v[i].all() and not v[j].any()
    return ix


def measure(new):
    assert new[:,1].min()>0
    parts=labels(new)/new[:,1,None]
    return np.column_stack([parts[:,:3].sum(1),parts[:,3:],parts.sum(1)])


def differences(ix,r,y):
    i,j=ix.T
    assert len(i)>1 and y.shape==(len(r),4)
    d=y[i]-y[j]
    np.testing.assert_allclose(d[:,:3].sum(1),d[:,3],atol=2e-14,rtol=0)
    dr=r[i]-r[j]
    tr=np.maximum(r[i],r[j])/np.minimum(r[i],r[j])
    return dict(pairs=len(i),positive=y[i].mean(0).tolist(),negative=y[j].mean(0).tolist(),
                delta=d.mean(0).tolist(),se=(d.std(0,ddof=1)/np.sqrt(len(d))).tolist(),
                risks=[r[i].mean(),r[j].mean()],gap=dr.mean(),residual=(d[:,3]-dr).mean(),
                ratio=[np.median(tr),tr.max()],fingerprint=signature(ix))


def coverage(t,x,y,r,a,arms):
    key=top(r[x])
    z=y[x]
    weighted=key@z
    rec=dict(slots=len(x),base=z.mean(0).tolist(),top=(weighted/key.sum()).tolist(),
             share=(weighted/z.sum(0)).tolist(),mean=r[x].mean(),hi=r[x][key>0].min(),
             task=t,history_none=int((a[x,2]==0).sum()),no_safety=int((a[x,3]==0).sum()),
             no_contact=int((a[x,4]==0).sum()))
    # Keep joint masses for adding across tasks. Use the same observed slot rates.
    rec['by_law']={name:dict(mass=float(w[x].sum()),top=float(w[x]@key),
                            outcome=(w[x]@z).tolist()) for name,w in arms.items()}
    return rec


def laws(t,r,plans):
    out={}
    for k,m in plans.items():
        p,q=probability(t,r,m)
        out[k+'_p']=p
        out[k+'_q']=q
        assert np.max(abs(q*(p/q)-p))<1e-15
    return out


def analyze(t,a,r,new,plans):
    arms=laws(t,r,plans)
    y=measure(new)
    ix=pairs(t,a,r)
    i,j=ix.T
    ratio=np.maximum(r[i],r[j])/np.minimum(r[i],r[j])
    assert ratio.max()<=1.1
    results={}
    for bound in (1.01,1.05,1.10):
        z=ix[ratio<=bound]
        row=differences(z,r,y)
        if bound==1.05:
            row['tasks']=[differences(z[t[z[:,0]]==u],r,y) for u in range(5)]
            assert sum(w['pairs'] for w in row['tasks'])==len(z)
            np.testing.assert_allclose(np.average([w['delta'] for w in row['tasks']],axis=0,
                weights=[w['pairs'] for w in row['tasks']]),row['delta'],atol=1e-13)
        results[f'{bound:.2f}']=row
    cov=[coverage(u,np.flatnonzero(t==u),y,r,a,arms) for u in range(5)]
    avg={}
    for name,w in arms.items():
        tmp=[v['by_law'][name] for v in cov]
        np.testing.assert_allclose(sum(v['mass'] for v in tmp),1)
        np.testing.assert_allclose(np.sum([v['outcome'] for v in tmp],axis=0),w@y)
        avg[name]=dict(top=sum(v['top'] for v in tmp),outcome=(w@y).tolist())
    share=.1*np.mean([v['top'] for v in cov],axis=0)/np.mean([v['base'] for v in cov],axis=0)
    assert abs(avg['P_p']['top']-.1)<1e-10
    np.testing.assert_allclose(avg['P_p']['outcome'],np.mean([v['base'] for v in cov],axis=0))
    return dict(completed=int(new[:,1].sum()),events=labels(new).sum(0).tolist(),min_n=int(new[:,1].min()),
                coverage=cov,share=share.tolist(),laws=avg,matched=results)


def run(root):
    a,c,x=collect(root,80)
    b,e,y=collect(root,84)
    assert b['previous']==a['actor'] and np.array_equal(c,e)
    old=x+y
    labels(old)
    t=c%5
    assert old[:,1].sum()==35728420 and old[:,2].sum()==979615
    plans={'P':np.ones(len(t),dtype=np.int64)}
    for name,path,h in [('M','dense97mildbag.json',OLD),('C','force105starts.json',FORCE)]:
        assert digest(Path(path))==h
        plans[name]=allocation(t,old,WEIGHTS[name])
        assert json.loads(Path(path).read_bytes())['copies']==plans[name].tolist()
    windows={}
    risk_file=root/b['job']/'risk-128000.pt'
    expected=b['risk']
    for k in PINS:
        d,h=receipts(k,'P')
        assert h[d['stem']+'.json']==PINS[k] and d['reference']['risk']==expected
        raw=checked(risk_file,expected)
        score=raw['scores']
        assert score.dtype==torch.float64 and score.numel()==len(t) and torch.isfinite(score).all()
        if k==88:
            assert fingerprint([score])==b['scores']
        p=.2/torch.bincount(torch.from_numpy(t))[torch.from_numpy(t)].double()
        q=.5/len(t)+.5*score/score.sum()
        assert fingerprint([p,q])==d['reference']['table']
        assert fingerprint([(p/q).float()])==d['reference']['ratio']
        new=load_future(root,k,c)
        rec=analyze(t,old,score.numpy(),new,plans)
        rec.update(risk=expected,scores=fingerprint([score]),age=(k-4)*1000,table=d['reference']['table'])
        windows[k]=rec
        risk_file=root/d['stem']/'risk-128000.pt'
        expected=d['refresh'][-1]['sha']
    return dict(history=HISTORY,arms=PINS,columns=STATS,critical=Z,windows=windows)


if __name__=='__main__':
    torch.set_num_threads(4)  # Match the summation order in the parent-table receipts.
    print(json.dumps(run(Path(sys.argv[1])/'target20'/'search'),indent=2,allow_nan=False))
