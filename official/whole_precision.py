"""Recover the policy gradient by adding a separately backpropagated difference."""
from pathlib import Path
import sys
import json
import torch
import numpy as np
from whole_audit import PIN, CODE, POLICY, TAG, PREFIX, INDEX, D, sha
from whole_gradient import CANDIDATE
from whole_stats import ARMS

NAMES=('fixed','updated')


def measure(items):
    """Accumulate unbiased within-card trace variance in double precision."""
    norms=[]
    total=None
    sq=None
    for native,delta in items:
        assert native.ndim==2 and native.shape[0]==3 and delta.shape==native[1:].shape
        assert native.isfinite().all() and delta.isfinite().all()
        native=native.double()
        reconstructed=native[:1]+delta.double()
        scale=native[1:].norm(dim=1)
        err=(reconstructed-native[1:]).norm(dim=1)
        diff=(native[1:]-native[:1]).norm(dim=1)
        assert (scale>0).all() and (diff>=0).all()
        norms.append(torch.stack((err/scale,diff/scale,delta.double().norm(dim=1)/scale),-1).tolist())
        y=torch.cat((native,reconstructed))
        if total is None:
            total=torch.zeros_like(y)
            sq=torch.zeros(y.shape[0],dtype=y.dtype)
        total.add_(y)
        sq+=(y*y).sum(dim=1)
    n=len(norms)
    assert n>=2
    v=(sq-(total*total).sum(dim=1)/n)/(n-1)
    assert (v>0).all() and v.isfinite().all()
    return v.numpy(),np.array(norms)


def read(jobs,m,part,prev,records):
    start,n=INDEX[part]
    job=jobs/('Fz'+m.capitalize()+part.capitalize()+TAG)
    folder=job/PREFIX
    assert sha(job/'freeze.sha')==PIN
    assert len(list(folder.glob('changes-*.pt')))==len(list(folder.glob('gradient-*.pt')))==n
    for i in range(start,start+n):
        direct=folder/f'gradient-{i}.pt'
        delta=folder/f'changes-{i}.pt'
        assert sha(direct)==prev[i]['sha']
        a=torch.load(direct,map_location='cpu',weights_only=True)
        d=torch.load(delta,map_location='cpu',weights_only=True)
        assert tuple(a)==CANDIDATE and tuple(d)==NAMES
        x=[a[k] for k in ('original',*NAMES)]
        y=[d[k] for k in NAMES]
        assert all(q.shape==(D,) and q.dtype==torch.float32 for q in x+y)
        records.append(dict(index=i,gradient=prev[i]['sha'],change=sha(delta)))
        yield torch.stack(x),torch.stack(y)


def summarize(variances,errors,prior=None):
    assert variances.ndim==2 and variances.shape[1]==5
    assert errors.ndim==3 and errors.shape[1:]==(2,3)
    v=variances.mean(axis=0)
    values={}
    for j,k in enumerate(NAMES):
        direct,recomposed=v[j+1],v[j+3]
        a,b=(direct-v[0])/v[0],(recomposed-v[0])/v[0]
        if prior is not None:
            row=prior[k+'_minus_original']
            np.testing.assert_allclose([v[0],direct,a],
                                       [row['control'],row['candidate'],row['metrics']['variance']['value']],
                                       rtol=1.e-9,atol=2.e-11)
        e,shift,linear=errors[:,j,:].T
        values[k]=dict(direct=float(a),recomposed=float(b),gap=float(b-a),
                       median_error=float(np.median(e)),maximum_error=float(e.max()),
                       median_effect=float(np.median(shift)),median_recomposition=float(np.median(linear)),
                       per_pair_gap=((variances[:,j+3]-variances[:,j+1])/variances[:,0]).tolist())
    return values


def run(jobs,original):
    z=json.loads(original.read_bytes())
    assert (z['actor'],z['version'],z['source'])==(POLICY,CODE,PIN)
    mode=z['mode']
    parts={'pilot':['pilot'],'formal':['first','second']}[mode]
    n=sum(INDEX[k][1] for k in parts)
    assert n==z['repetitions']
    by_rule={}
    for m in ARMS:
        prev={r['index']:r for r in z['files'][m]}
        assert len(prev)==len(z['files'][m])==n
        records=[]
        rows=[measure(read(jobs,m,p,prev,records)) for p in parts]
        var=np.stack([r[0] for r in rows])
        norms=np.concatenate([r[1] for r in rows],axis=0)
        assert norms.shape==(n,2,3) and len(records)==n
        for rec,d in zip(records,norms):
            rec['relative_error']=d[:,0].tolist()
            rec['relative_effect']=d[:,1].tolist()
            rec['relative_recomposition']=d[:,2].tolist()
        prior=z['study']['arms'][m]['pairs'] if mode=='formal' else None
        by_rule[m]=dict(variance=var.tolist(),results=summarize(var,norms,prior),records=records)
    return dict(mode=mode,source=PIN,actor=POLICY,version=CODE,original=sha(original),repetitions=n,
                columns=['original','fixed','updated','fixed_reconstructed','updated_reconstructed'],
                order=list(NAMES),arms=by_rule)


if __name__=='__main__':
    torch.set_num_threads(6)
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))
