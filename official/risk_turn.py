"""Compare window-start and midpoint scores on the very same subsequent training starts."""
from pathlib import Path
import sys,json
import torch
import numpy as np
from risk_match import PINS,HISTORY,collect,checked,receipts,signature,fingerprint,top,pairs
from fresh_read import controls,failed_rows,FIELDS,WIDTH,TICKS,HALF,LAST,N
from force_bounds import partition


def ratio(xmin,xmax,w,d):
    """Sharp bounds for sum(w*d*x)/sum(w*x). Coefficients may be fractional and signed."""
    assert w.shape==d.shape==xmin.shape==xmax.shape and w.ndim==1
    assert np.all((w>0)&(xmin>=0)&(xmax>=xmin)) and np.isfinite(w+d).all()
    assert w@xmin>0
    base=w*xmin
    extra=w*(xmax-xmin)
    idx=np.argsort(d,kind='stable')
    a,b=(base@d),base.sum()
    def side(i,m):
        n=a+np.cumsum(extra[i]*d[i])
        q=b+np.cumsum(extra[i])
        return m([a/b,m(n/q)])
    bounds=[side(idx,np.min),side(idx[::-1],np.max)]
    # At an extremum each free count can be pushed to the preferred endpoint.
    for sign,t in zip((-1,1),bounds,strict=True):
        x=np.where(sign*(d-t)>0,xmax,xmin)
        assert abs(((w*x)@d)/(w@x)-t)<1e-10
    return [float(x) for x in bounds]


def by_slot(group,k,size,inside,n):
    """Condition on all observed contacts per rank, slot and one of three action bins."""
    a=np.bincount(group[inside],minlength=n*3)
    b=size-a
    assert np.all((b>=0)&(size>=k)&(k>=0))
    low=np.maximum(0,k-b)
    high=np.minimum(a,k)
    assert np.all((0<=low)&(low<=high))
    return np.stack([x.reshape(n,3).sum(1) for x in (low,high)],1)


def later(t):
    return (t>HALF)&(t<=LAST)


def read(path,d,row,task,score):
    seed=row['seed']
    log,data,_=controls(path,row)
    info=checked(path/f'coverage-control-{seed}.pt',row['coverage'])
    assert list(info['fields'])==FIELDS and info['loss'] and info['ticks']==TICKS and info['n']==WIDTH
    raw=info['rows'].numpy()
    assert len(raw)==row['raw_failures']==row['unique_failed_starts']
    y=failed_rows(raw,data,np.zeros(len(data),dtype=np.int64))
    when=data[:,0]//WIDTH
    starts=np.bincount(data[later(when),1],minlength=N)
    hit=later(raw[:,1].astype(np.int64)//WIDTH)
    fail=np.bincount(y['slot'][hit],minlength=N)
    safe=np.bincount(y['slot'][hit&(y['safety']==1)],minlength=N)
    assert np.all(starts>=fail) and np.all(fail>=safe)
    cells=log['slots']['cells']
    assert np.array_equal(task,cells.numpy()%5)
    counts=log['slots']['counts'][1].numpy()
    g,k,_,size=partition(y['slot'],y['safety'],y['length'],counts,task)
    force=by_slot(g,k,size,hit[y['safety']==1],N)
    assert np.all(force[:,1]<=safe)
    law=log['draw_summary']['versions']
    for j,r in enumerate(score):
        q=.5/N+.5*r/r.sum()
        torch.testing.assert_close(law[j],q,atol=0,rtol=3.e-14)
    assert fingerprint([log['p'],law[0]])==d['reference']['table']
    return np.column_stack([starts,fail,safe,force])


def review(task,a,raw,scores):
    t=task
    den,failed,safe,lo,hi=raw.T
    names=('before','after','change')
    groups=[]
    for u in scores:
        mask=np.zeros(len(t))
        for j in range(5):
            mask[t==j]=top(u[t==j])
        groups.append(mask)
    old,new=groups
    groups.append(new-old)
    p=.2/np.bincount(t)[t]
    q=.5/len(t)+.5*scores[1]/scores[1].sum()
    w=p/q
    out={}
    for kind,wt in [('observed',np.ones_like(t,dtype=float)),('adjusted',w)]:
        view={}
        for key,m in zip(names,groups,strict=True):
            view[key]=dict(force=ratio(lo,hi,wt,m),
                  fail=float((wt*failed)@m/(wt@failed)),
                  safety=float((wt*safe)@m/(wt@safe)),draw=float((wt*den)@m/(wt@den)))
        for z in ('fail','safety','draw'):
            assert abs(view['after'][z]-view['before'][z]-view['change'][z])<1e-11
        out[kind]=view
    idx=pairs(task,a,scores[1])
    good=idx[np.all(den[idx]>0,axis=1)]
    i,j=good.T
    def rates(z):
        return [float((w[z]/den[z]).mean()) for w in (failed,safe,lo,hi)]
    left,right=rates(i),rates(j)
    assert len(i)==len(j)>1
    loss=[left[2]-right[3],left[3]-right[2]]
    match=dict(pairs=len(i),missing=len(idx)-len(i),all=signature(idx),positive=left,negative=right,
               force=loss,total=left[0]-right[0],mean=[float(scores[1][u].mean()) for u in (i,j)])
    return dict(coverage=out,match=match,draws=int(den.sum()),failures=int(failed.sum()),
                safety=int(safe.sum()),force=[int(lo.sum()),int(hi.sum())],
                reallocated=float(p@np.maximum(new-old,0)),missing=int((den==0).sum()))


def run(root):
    v,c,x=collect(root,80)
    b,e,y=collect(root,84)
    assert v['actor']==b['previous'] and np.array_equal(c,e)
    task=c%5
    old=x+y
    path=root/b['job']/'risk-128000.pt'
    sha=b['risk']
    out={}
    for k in PINS:
        d,h=receipts(k,'P')
        assert h[d['stem']+'.json']==PINS[k] and d['reference']['risk']==sha
        folder=root/d['stem']
        nxt=d['refresh'][0]['sha']
        score=[checked(z,w)['scores'] for z,w in [(path,sha),(folder/'risk-64000.pt',nxt)]]
        assert all(v.shape==(N,) and v.dtype==torch.float64 for v in score)
        by=[read(folder,d,row,task,score) for row in d['ranks']]
        rec=review(task,old,sum(by),[u.numpy() for u in score])
        rec.update(first=sha,second=nxt,controls=[signature(z) for z in by])
        out[k]=rec
        path=folder/'risk-128000.pt'
        sha=d['refresh'][-1]['sha']
    return dict(history=HISTORY,arms=PINS,start=HALF+1,stop=LAST,windows=out)


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1])/'target20'/'search'),indent=2,allow_nan=False))
