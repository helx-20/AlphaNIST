"""Ties, thinning by eligibility, finite step budgets and safety before success."""
import torch
from cycle_factor import FULL,REF,MAX,RULES,FLAGS,columns,select,Endpoints
from fork_head import merit


def run():
    torch.manual_seed(625)
    torch.set_num_threads(2)
    order=torch.randperm(FULL)
    w=torch.rand(FULL)+.1
    pred=torch.rand((FULL,2),dtype=torch.double)*35+.2
    z=columns(w,pred)
    assert torch.equal(z[:,-1],merit(pred,w))
    assert torch.allclose(z[:,0],1./pred[:,1].clamp_min(8.))
    for n in (0,1,23,24,25,120,250,FULL-2*REF):
        live=torch.ones(FULL,dtype=torch.bool)
        live[order[2*REF+n:]]=False
        k=min(n,MAX)
        out=select(order,live,z,pred[:,1])
        candidates=order[2*REF:2*REF+n]
        assert set(out.destination.tolist())<=set(order[REF:2*REF].tolist())
        assert out.eligible==n and out.use.shape==(len(out.source),len(RULES))
        for j in range(5):
            expected=candidates.tolist()
            if j:
                expected.sort(key=lambda i:-float(z[i,j-1]))
            assert out.source[out.use[:,j]].tolist()==sorted(expected[:k])
    both=torch.ones_like(z)
    out=select(order,live,both,pred[:,1])
    assert len(out.source)==24 and out.use.all()
    i=order[2*REF:2*REF+120]
    for j in range(4):
        both[i[24*(j+1):24*(j+2)],j]=2
    out=select(order,live,both,pred[:,1])
    assert len(out.source)==120 and torch.all(out.use.sum(1)==1)
    e=Endpoints(torch.tensor([0,1]),torch.tensor([2,3]))
    events=torch.zeros(4,5,dtype=torch.bool)
    term=lambda k:events[:,FLAGS.index(k)]
    events[0,[0,3]]=True
    events[2,3]=True
    e.step(term,events.any(1))
    events.zero_()
    events[:,4]=True
    e.step(term,events.any(1))
    events[:,3]=True
    e.step(term,events.any(1))
    a=e.close(32,torch.tensor([33,34,33,34]))
    assert a['steps'].tolist()==[[1,1],[2,2]]
    assert a['terminal'].int().tolist()==[[[1,0,0,1,0],[0,0,0,1,0]],[[0,0,0,0,1],[0,0,0,0,1]]]
    print('five pre-action rules, full 120-way union, simultaneous flags and later resets ok')


if __name__=='__main__':
    run()
