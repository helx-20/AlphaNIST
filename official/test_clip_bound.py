"""Directly enumerate columns, directions and list permutations in small examples."""
import itertools
import numpy as np
import torch
from clip_bound import vertices,minorant,floor,excluded
from clip_scatter import kernel,compress


def exact(seed):
    rng=np.random.default_rng(seed)
    n,t=28,5
    def y(d):
        return torch.from_numpy(rng.normal(size=(n,t,d)))
    terms=[(True,y(3),y(2)),(False,y(6),y(6)),(True,y(7),y(1))]
    ds=y(3)
    ent=torch.tensor([.012,.015,.02],dtype=torch.double)
    w=torch.from_numpy(rng.uniform(.1,3.,(n,t)))
    a=torch.from_numpy(rng.normal(size=(n,t)))
    parts=[ds]
    for affine,x,dy in terms:
        col=torch.einsum('bti,btj->btij',dy,x).flatten(2) if affine else x*dy
        parts.extend([col,dy])
    v=torch.cat(parts,-1)
    h=torch.zeros_like(v)
    h[:,:,:3]=ent
    mat=torch.stack((v*a[:,:,None],v,h),-1)*w[:,:,None,None]
    residual=mat-mat.mean(1,keepdim=True)
    k=kernel(terms,ds)
    torch.testing.assert_close(k,v@v.transpose(1,2))
    rows,gram=compress(k,ds,ent,a,w)
    for got,q in [(rows,mat),(gram,residual)]:
        torch.testing.assert_close(got,torch.einsum('btdi,btdj->bij',q,q))
    vertices0,b=vertices(np.array([1.,1.,2.]),1.,n*t)
    lower,_=minorant(gram.numpy(),vertices0,b)
    mix=rng.dirichlet(np.ones(4),size=(40,n))
    weights=torch.from_numpy((mix@vertices0)/(b-rng.uniform(0.,.002,size=(40,n,1))))
    actual=torch.einsum('btdc,ibc->ibtd',mat,weights)
    truth=(actual-actual.mean(2,keepdim=True)).square().sum((2,3))
    assert np.all(truth.numpy()>=lower)
    # A shared normalization and a common, rather than column-specific, center.
    chosen=torch.einsum('btdc,ic->ibtd',mat,weights[:,0])
    pop=(chosen-chosen.mean((1,2),keepdim=True)).square().sum((1,2,3))
    assert np.all(pop.numpy()>=lower.sum())
    for g in [np.ones_like(gram.numpy()),np.zeros_like(gram.numpy())]:
        check,edge=minorant(g,vertices0,b)
        assert (check>=0).all() and (check<=edge).all()


def main():
    torch.set_num_threads(2)
    for j in range(20):
        exact(j)
    c=np.array([.2,1.2,3.,0.,2.,7.,-.0,1.9])
    for rho in (0,.5,1):
        y=floor(c,rho)
        for ix in itertools.combinations(range(8),2):
            prob=np.full(8,rho/4)
            prob[list(ix)]+=1-rho
            assert abs(prob.sum()-2)<1.e-10 and prob.min()>=rho/4
            assert prob@c>=y-1.e-10
    assert abs(floor(c,1)-.25*c.sum())<1.e-9
    assert abs(floor(c,.5)-.125*c.sum())<1.e-10
    cost=np.array([[.5,.2,.1,4.],[.04,.7,.6,.3]])
    options=list(itertools.product(range(4),repeat=4))
    table=[]
    for y in itertools.product(options,repeat=2):
        p=np.asarray([np.bincount(z,minlength=4) for z in y])
        table.append([np.sum(p==0),(p*cost).sum()/8])
    a=np.array(table)
    for budget in np.linspace(.01,.85,26):
        feasible=a[a[:,1]<=budget,0]
        record=excluded(cost,budget)
        if not len(feasible):
            assert record is None
        else:
            assert record['count']==feasible.min()
    print('20 dense, rank-deficient and zero kernels, 22,400 direct normalizations, list centers and marginal floors passed')


if __name__=='__main__':
    main()
