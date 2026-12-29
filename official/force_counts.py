"""Separate cause scores, rounded copies, target masses and pre-refresh sampling probabilities."""
import sys,json,torch
from pathlib import Path
import numpy as np
from force_pick import collect,labels,signature,probability,digest,OLD,fingerprint,allocation
from force_constants import DIGEST

CATEGORIES=('no_history','all_success','one_force','all_force_repeated','other_all_failed',
            'success_and_force','success_and_other_only')


def buckets(n,f,c):
    assert np.all((0<=c)&(c<=f)&(f<=n))
    return np.select([n==0,f==0,(c==1)&(n==1),c==n,f==n,c>0],[0,1,2,3,4,5],6)


def effective(a):
    return float(a.sum()**2/(a@a)) if a.any() else None


def summarize(root):
    assert digest(Path('dense97mildbag.json'))==OLD and digest(Path('force105starts.json'))==DIGEST
    path=root/'target20'/'search'
    _,cells,x=collect(path,80)
    rec,cells2,y=collect(path,84)
    assert np.array_equal(cells,cells2)
    task=cells%5
    h=x+y
    n,f=h[:,1:3].T
    z=labels(h)
    force=z[:,:3].sum(1)
    b=buckets(n,f,force)
    coeff=(n-f)/np.maximum(1,n*(n-1))
    scores=z*coeff[:,None]
    file=path/rec['job']/'risk-128000.pt'
    assert digest(file)==rec['risk']
    risk=torch.load(file,weights_only=True,map_location='cpu')['scores']
    assert fingerprint([risk])==rec['scores']
    items=[]
    for fpath,mult in [('dense97mildbag.json',1),('force105starts.json',3)]:
        v=json.loads(Path(fpath).read_bytes())
        m=np.array(v['copies'],dtype=np.int64)
        assert np.array_equal(m,allocation(task,h,[mult]*3+[1]*2))
        assert (m[b<5]==1).all() and m.sum()==524288
        p,q=probability(task,risk.numpy(),m)
        assert signature(m)==v['array'] and fingerprint([torch.from_numpy(p),torch.from_numpy(q)])==v['table']
        items.append((m,p,q))
    m,c=[v[0] for v in items]
    def describe(i):
        def data(j):
            summary=dict(slots=int(j.sum()),completed=int(n[j].sum()),failures=z[j].sum(0).tolist())
            for tag,(r,p,q) in zip(('M','C'),items,strict=True):
                extra=r[j]-1
                d=dict(extras=int(extra.sum()),distinct=int((extra>0).sum()),ess=effective(extra),
                       peak=int(extra.max(initial=0)),p=float(p[j].sum()),q=float(q[j].sum()))
                summary[tag]=d
            return summary
        s=scores[i].sum(0)
        r=s.copy()
        r[:3]*=3
        diff=(c[i]-m[i])
        assert diff.sum()==0
        return dict(all=data(i),strata={k:data(i&(b==v)) for v,k in enumerate(CATEGORIES)},
                    old_share=(s/s.sum()).tolist(),new_share=(r/r.sum()).tolist(),
                    moved=int(diff[diff>0].sum()),lost=int(((c[i]==1)&(m[i]>1)).sum()),
                    gained=int(((m[i]==1)&(c[i]>1)).sum()),
                    tv_target=float(np.abs(items[0][1][i]-items[1][1][i]).sum()/2),
                    tv_draw=float(np.abs(items[0][2][i]-items[1][2][i]).sum()/2))
    tasks=[describe(task==t) for t in range(5)]
    total=describe(task>=0)
    # Raw score masses require task-wise normalization before combining.
    for key in ('old_share','new_share'):
        total[key]=np.average([v[key] for v in tasks],axis=0,weights=[v['all']['slots'] for v in tasks]).tolist()
    assert total['moved']==sum(v['moved'] for v in tasks)==40140
    return dict(old=OLD,new=DIGEST,score=rec['scores'],total=total,tasks=tasks)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(summarize(Path(sys.argv[1])),allow_nan=False,indent=2))
