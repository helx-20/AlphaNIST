"""Check lifetime masks, per-decision accounting and centered contribution against enumeration."""
import torch
import numpy as np
from cycle_rule import lengths,length_fit,select,mask,centered,FULL,MAX,REF,POP
from fork_opportunity import cross_pair


def main():
    torch.set_num_threads(2)
    torch.manual_seed(17309)
    e=torch.rand(FULL)
    t=torch.randint(1,318,(FULL,))
    table=length_fit(e,e,t)
    l=lengths(table,e,e)
    assert l.shape==e.shape and table['count'].sum()==FULL and table['total'].sum()==t.sum()
    other=length_fit(torch.ones(12),torch.ones(12),torch.ones(12)*17)
    assert (lengths(other,e,e)==17).all()
    order=torch.randperm(FULL)
    prob=torch.rand(FULL)
    value=torch.rand(FULL)
    weight=torch.rand(FULL)*2.+.01
    for n in [0,1,23,24,100,POP]:
        alive=torch.ones(FULL,dtype=torch.bool)
        alive[order[2*REF+n:]]=False
        h=select(order,alive,weight,value,prob,l)
        assert h.eligible==n and (h.use.sum(0)==min(MAX,n)).all()
        assert len(h.source)==len(h.destination)==len(h.use)<=MAX*4
        assert set(h.source.tolist())<=set(order[2*REF:].tolist())
        assert set(h.destination.tolist())<=set(order[REF:2*REF].tolist())
        s=weight.double()**2*prob.double()*(1-prob.double())
        for j,score in enumerate([torch.zeros(FULL),value,s,s/l.clamp_min(8)]):
            best=sorted(order[2*REF:2*REF+n].tolist(),key=lambda k:-float(score[k]))[:MAX]
            assert sorted(best)==h.source[h.use[:,j]].tolist()
        learned=50.-value.double()
        b=select(order,alive,weight,value,prob,l,learned=learned)
        assert b.eligible==n
        for j in (0,2,3):
            assert b.source[b.use[:,j]].tolist()==h.source[h.use[:,j]].tolist()
        best=sorted(order[2*REF:2*REF+n].tolist(),key=lambda k:-float(learned[k]))[:MAX]
        assert sorted(best)==b.source[b.use[:,1]].tolist()
        ties=select(order,alive,torch.ones(FULL),torch.zeros(FULL),torch.zeros(FULL),l)
        assert len(ties.source)==min(n,MAX) and ties.use.all()
    active=torch.rand(50)<.67
    out=[]
    terminal=torch.rand(96,50)<.04
    for block in terminal.split(32):
        z,active=mask(active,block)
        out.append(z)
    keep=torch.cat(out)
    for j in range(50):
        expected=0 if not keep[0,j] else next((i+1 for i,d in enumerate(terminal[:,j]) if d),96)
        assert keep[:,j].sum()==expected and keep[:expected,j].all()
        assert active[j]==bool(expected==96 and not terminal[-1,j])
    a,b=torch.randn(2,50,dtype=torch.double)
    y=torch.randn(19,2,50,dtype=torch.double)
    t=torch.randint(1,200,(19,2))
    w=torch.rand(19)
    actual=centered(y[:,0]-y[:,1],t[:,0]-t[:,1],w,a,b)/4
    g,d=cross_pair(y.numpy(),t.numpy(),w.numpy(),a.numpy(),b.numpy())
    np.testing.assert_allclose(actual.numpy(),g,atol=1.e-9)
    print('fixed cohort, ties, union masks, 32-step boundaries and two centers passed')


if __name__=='__main__':
    main()
