"""Read only W training records. Diagnose the scaling of the pre-clipping policy coefficients."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
import torch

POLICY="c55bdbd4bf7082b39a08d4097ad66e830f52e1bb"
PARENT="717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa"


def digest(p):
    g=sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(2**22),b''):
            g.update(x)
    return g.hexdigest()


def moments(s,t,n):
    m=s.sum()/n
    var=(t.sum()-n*m*m)/(n-1)
    assert np.isfinite(m) and np.isfinite(var) and var>0
    return m,np.sqrt(var)+1.e-8


def measure(z,n=4096):
    """Compare two normalizations on precisely the same selected rows and corrected weights."""
    aux=z['aux'].numpy()
    ids=z['ids'].numpy()
    pi=z['pi'].numpy()
    assert len(np.unique(ids))==len(ids)==n and ids.min()>=0 and ids.max()<4*n
    assert pi.shape==(4*n,) and abs(pi.sum()-n)<1.e-8 and np.all((pi>=.125)&(pi<=1.))
    assert aux.shape==(4*n,4) and np.isfinite(aux).all()
    w,s,t,mx=aux.T
    assert np.all((w>=mx)&(mx>0)&(w<=32.00000001*mx)&(mx<2.79))
    assert np.all(pi>=mx/11.16)
    m,r=moments(s,t,4*n*32)
    ms,rs=moments(s[ids],t[ids],n*32)
    base=w.sum()/(4*n*32)
    picked=z['weight']/(n*32)
    assert 0<picked<2.8 and 0<base<2.79
    np.testing.assert_allclose([m,r],[z['avg'],z['sd']],atol=2.e-7,rtol=1.e-6)
    np.testing.assert_allclose([base,w[ids].sum()],[z['mass'],z['original']],rtol=2.e-12)
    np.testing.assert_allclose((w[ids]/(4*pi[ids])).sum(),z['weight'],rtol=1.e-7)
    sq=t-2*m*s+32*m*m
    assert sq.min()>0
    # Check the invariants independently of the seed that selected the fragments.
    ht=(pi*(sq/(4*pi))).sum()/(sq.sum()/4)
    assert abs(ht-1.)<1.e-11
    alpha=base/picked
    beta=r/rs
    out=dict(slope=alpha*beta,shift=alpha*(m-ms)/rs,sd_multiplier=beta,weight_multiplier=alpha,
             selected_sd_ratio=rs/r,selected_mean_offset=(ms-m)/r,
             centered_share=sq[ids].sum()/sq.sum(),expected_share=(pi*sq).sum()/sq.sum(),
             corrected_share=(sq[ids]/(4*pi[ids])).sum()/sq.sum(),
             ceiling=np.mean(pi==1),ceiling_energy=sq[pi==1].sum()/sq.sum(),
             low=np.mean(pi==np.maximum(.125,mx/11.16)),
             failure_used=int(z['groups'][0,1].sum()),failure_all=int(z['groups'][:,1].sum()))
    assert 0<out['centered_share']<1 and 0<out['expected_share']<1
    assert 0<=out['ceiling']<=.25 and np.isfinite(list(out.values())).all()
    return out


def summary(rows):
    result={}
    for k in rows[0]:
        a=np.array([r[k] for r in rows])
        if k.startswith('failure_'):
            result[k]=int(a.sum())
        else:
            values=np.quantile(a,[.05,.50,.95])
            result[k]=dict(mean=float(a.mean()),p05=float(values[0]),median=float(values[1]),p95=float(values[2]))
    return result


def run(root,n):
    assert n in (36,2000)
    stem='WpickGrowplainS80U'+str(n)
    receipt=Path(stem+'.json')
    d=json.loads(receipt.read_bytes())
    assert d['code']==POLICY and d['method']=='wpick' and d['parent']==PARENT
    assert d['updates']==n and d['solver_faults']==0 and d['age']==84000+n
    folder=root/'target20'/'search'/stem
    by=[]
    proofs=[]
    for rank in range(2):
        f=folder/f'groups-{rank}.pt'
        proof=d['ranks'][rank]['hashes'][f.name]
        assert digest(f)==proof
        proofs.append(proof)
        book=torch.load(f,weights_only=True,map_location='cpu',mmap=True)
        assert book['method']=='focus' and book['rank']==rank and book['updates']==n==len(book['rows'])
        assert [z['step'] for z in book['rows']]==list(range(1,n+1))
        by.append([measure(z) for z in book['rows']])
        del book
    def section(left,right):
        r=summary(by[0][left:right]+by[1][left:right])
        return dict(start=left+1,end=right,pools=2*(right-left),**r)
    whole=section(0,n)
    h=500 if n==2000 else 36
    windows=[section(t,t+h) for t in range(0,n,h)]
    for k,v in [('failure_used','selected_failures'),('failure_all','failed')]:
        assert sum(x[k] for x in windows)==whole[k]==d['total'][v]
    return dict(n=n,receipt=digest(receipt),groups=proofs,all=whole,windows=windows,
                code=POLICY,rows_per_card=131072,ddof=1,source=digest(Path(__file__)))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,sort_keys=True,allow_nan=False))
