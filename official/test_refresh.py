"""Lineage, uniform state selection, no held-out influence and snapshot reproduction."""
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

from refresh_build import build
from refresh_fit import signature,train
from refresh_samples import Cohort,Reservoir,validate,schedule,META
from state_risk import Risk,load


def reservoir():
    n=5
    c=Cohort(353,3,1)
    roots=torch.arange(n)
    a=torch.zeros(n,dtype=torch.long)
    r=Reservoir(n,'cpu',1)
    obs=torch.arange(n)[:,None].expand(-1,294).float()
    r.observe(obs,a,roots)
    src=torch.tensor([0])
    dst=torch.tensor([1])
    r.copy(src,dst)
    roots[1]=roots[0]
    r.observe(obs+8,a+1,roots,torch.tensor([.7,.8,.2,.75,.1]))
    ok=torch.ones(n,dtype=torch.bool)
    unsafe=torch.tensor([False,True,False,True,False])
    r.close(2,c,roots,a+1,roots,roots%5,torch.tensor([.5,.5,4/3,4/3,4/3]),
            ok,unsafe,unsafe)
    # Simulate a 350-step timeout with the first frame still selected.
    roots=torch.arange(n)+2*n
    r.observe(obs+50,a,roots)
    r.close(c.at-1,c,roots,a+349,roots,roots%5,torch.ones(n),ok,ok,ok&False)
    r.close(c.at,c,roots,a,roots,roots%5,torch.ones(n),~ok,~ok,~ok)
    data=r.collect(c)
    m=data['meta']
    assert data['x'][:,0].tolist()==[0,0,10,3,12,50,51,52,53,54]
    assert m[:2,5:7].tolist()==[[0,6],[1,6]]
    assert m[:2,4].tolist()==[0,0] and m[2:5,6].tolist()==[16,16,16]
    val=validate(data,c,n)
    assert (m[val,5]==2).all() and val.tolist()==[False]*5+[True]*5
    for i,j in ((0,1),(2,6),(5,4),(9,3)):
        old=m[i,j].clone()
        m[i,j]=-1
        try:
            validate(data,c,n)
        except AssertionError:
            pass
        else:
            raise AssertionError('invalid record accepted')
        m[i,j]=old
    # Empirical distribution of each path's retained observation.
    r=Reservoir(12000,'cpu',3)
    for step in range(8):
        r.observe(torch.full_like(r.x,float(step)),torch.full((r.n,),step),torch.arange(r.n))
    assert torch.equal(r.x[:,0],r.pick.float())
    assert (torch.bincount(r.pick)-1500).abs().max()<160


def fitting(folder):
    n=64
    cohort=Cohort(400,50,10)
    assert [(c.at,c.check-c.start,c.stop-c.check) for c in schedule(5000)]==[(32000,14400,1600),(96000,14400,1600)]
    old=Risk(3).state_dict()
    paths=[]
    for rank in range(2):
        i=torch.arange(n*50)
        label=torch.randint(2,(len(i),))
        ones=torch.ones_like(i)
        m=torch.stack([i,i,i%n,ones,ones*0,label,12*ones,i%5],1)
        file=folder/f'row-{rank}.pt'
        torch.save(dict(at=400,rank=rank,fields=META,network=signature(old),meta=m.int(),
                        x=torch.randn(len(i),294)),file)
        paths.append(file)
    before=torch.random.get_rng_state()
    with torch.inference_mode(),torch.device('cpu'):
        a=train(old,paths,cohort,n=n)
    assert torch.equal(before,torch.random.get_rng_state())
    d=load(paths[0])
    d['x'][-640:]*=5
    d['meta'][-640:,5]=1
    torch.save(d,paths[0])
    b=train(old,paths,cohort,n=n)
    assert a['summary']['current']==b['summary']['current']!=signature(old)
    assert a['summary']['before']!=b['summary']['before']
    assert a['summary']['sources'][0]['held']['paths']==640


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(9172)
    reservoir()
    with TemporaryDirectory() as d:
        root=Path(d)
        fitting(root)
        repo=Path(__file__).resolve().parents[1]
        v=build(repo,root/'v',True)
        assert v==build(repo,root/'v',False)
        x=root/'v'/'commit_guard.py'
        x.write_text(x.read_text()+'\n')
        try:
            build(repo,root/'v',False)
        except AssertionError:
            pass
        else:
            raise AssertionError('changed implementation')
    print('REFRESH_OK')
