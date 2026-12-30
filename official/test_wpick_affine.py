"""Check the affine identity against directly calculated coefficients for every selected row."""
import numpy as np
import torch
from wpick_affine import measure,summary
from wpick_rollout import manifest,correction,split_counts


def case(n,r,j):
    rng=np.random.default_rng(118+j+r*4000)
    w=torch.tensor(rng.uniform(.1,1.997,(4*n,32)),dtype=torch.float32)
    a=torch.tensor(rng.normal(size=(4*n,32))*rng.lognormal(size=(4*n,1))-.03,dtype=torch.float32)
    tasks=torch.from_numpy(rng.integers(0,5,size=w.shape))
    done=torch.from_numpy(rng.random(w.shape)<.02)
    aux,pi,pick,_=manifest(dict(weights=w,returns=a[:,:,None],values=torch.zeros_like(a[:,:,None])),j,r)
    fixed=correction(w[pick].T,pi,pick).T.double()
    z=dict(aux=aux,ids=torch.from_numpy(pick.astype(np.int32)),pi=torch.from_numpy(pi),weight=fixed.sum().item(),
           avg=a.mean().item(),sd=a.std().item()+1.e-8,mass=w.double().mean().item(),original=w[pick].double().sum().item(),
           groups=split_counts(tasks,done,pick))
    d=measure(z,n)
    x=a.double()
    b=x[pick]
    pool=(b-x.mean())/(x.std()+1.e-8)
    used=(b-b.mean())/(b.std()+1.e-8)
    adjusted=(pool*d['slope']+d['shift'])*fixed/w.double().mean()
    np.testing.assert_allclose(adjusted,used*fixed/fixed.mean(),rtol=2.e-10,atol=1.e-10)
    assert abs(d['centered_share']-float(((b-x.mean())**2).sum()/((x-x.mean())**2).sum()))<1.e-12
    assert abs(d['slope']-d['sd_multiplier']*d['weight_multiplier'])<1.e-12
    if n<=128:
        for k in ('avg','sd','mass','original','weight','ids'):
            bad={**z,k:torch.zeros_like(z['ids']) if k=='ids' else z[k]+.5}
            try:
                measure(bad,n)
            except AssertionError:
                continue
            raise AssertionError(k+' accepted')
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    rows=[case(n,r,t) for n in (32,128,4096) for r in (0,1) for t in (1,36,2000)]
    assert summary(rows)['failure_all']==sum(t['failure_all'] for t in rows)
    print('18 pools, explicit row coefficients, sufficient statistics and corruptions passed')
