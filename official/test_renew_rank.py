"""Rule equality, restrictions and fork-budget checks at the age and time boundaries."""
import torch
from test_fork_head import fixture
from fork_head import fit_xy,representation,forecast,merit
from cycle_rule import length_fit,TIMES
from renew_split import allocate
from renew_rank import duration,score


def main():
    torch.set_num_threads(2)
    net=fixture()
    n=180
    w=0.01+2.*torch.rand(n)
    obs=torch.randn(n,294)
    v=torch.rand(n)
    age=torch.arange(n)
    x=representation(net,obs,v,age)
    p=x[:,258]
    tables={t:length_fit(v,p,torch.full_like(v,t)) for t in TIMES}
    where=[31,32,48,49,80,81,112,113,128,129]
    assert duration(tables,v,p,age)[where].tolist()==[32.,32.,32.,64.,64.,96.,96.,128.,128.,128.]
    params=dict(model=net,params=fit_xy(x,torch.stack([1.+v,10.+age],1).double()))
    y,q,estimate=score('duration',params,tables,obs,v,age,w)
    assert torch.equal(p,q)
    assert torch.allclose(y,p*(1-p)*w.double().square()/duration(tables,v,p,age))
    y,q,z=score('head',params,tables,obs,v,age,w)
    assert torch.equal(z,forecast(params,obs,v,age)) and torch.equal(y,merit(z,w))
    rng=torch.Generator().manual_seed(4278)
    task=age%5
    lineage=torch.ones(n)
    lineage[33:40]=.5
    age[:20]=0
    a,b=allocate(task,age,lineage,y,rng,20,restricted=True)
    assert b==(90,20,20,10) and (a.dst<20).all()
    assert (age[a.src]>=32).all() and (age[a.src]<=128).all() and (lineage[a.src]==1).all()
    for direction in [-1.,1.]:
        a,b=allocate(task,age,lineage,age*direction,rng,20,restricted=True)
        assert a.src[0]==(32 if direction<0 else 128)
    a,b=allocate(task,age.clamp_max(31),lineage,y,rng,20,restricted=True)
    assert b==(0,20,0,0) and not a.src.numel()
    print('pre-decision ranks, ages, terminal donors, single fork and nearest time ties passed')


if __name__=='__main__':
    main()
