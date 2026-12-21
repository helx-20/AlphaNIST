from types import SimpleNamespace as Obj
import torch
from branch_gate import choose,replay,COPIES


def test():
    g=torch.Generator().manual_seed(17)
    n=2560
    ids=torch.arange(n)
    active=ids%7!=0
    task=ids%5
    scores=dict(safety=ids.float()/n,equal=1-ids.float()/n)
    selected,tier,pool=choose(task,active.int(),scores,g,20)
    assert selected.numel()==5*3*20 and active[selected].all()
    assert torch.equal(task[selected].view(5,3,20)[:,:,0],torch.arange(5)[:,None].expand(5,3))
    for t,group in enumerate(selected.view(5,3,20)):
        ok=torch.where((task==t)&active)[0]
        a,_,_=pool[t]
        assert a==len(ok)
        assert (group[1]>=ok[-(a//10)]).all() and (group[2]<=ok[a//10-1]).all()
        assert len(group[0].unique())==20
    assert (tier.view(5,3,20)[:,0]==1).all()
    assert torch.isin(tier.view(5,3,20)[:,1:],torch.tensor([2,4,8])).all()
    n=64
    age=torch.zeros(n,dtype=torch.long)
    def assign(x,ids,obs,live):
        assert not live[ids].any()
        age[ids]=x['age']
        return torch.zeros(len(ids))
    def step(env,a):
        age.add_(1)
        done=age>=23
        term=torch.zeros(n,6,dtype=torch.bool)
        term[done,5]=True
        age[done]=0
        return {},done,term
    clone=Obj(env=Obj(num_envs=n,device='cpu',get_observations=lambda:{}),
              insert=assign,restore=lambda x:None)
    states=dict(age=1+torch.arange(100)%22)
    result=replay(clone,lambda *a,**kw:torch.rand(n,8),states,step,lambda:None,172,23)
    assert (result['length']==23-states['age'][:,None]).all()
    assert result['flags'][:,:,5].all() and (result['spread']>0).all()
    assert (result['start']==result['start'][:,0:1]).all()
    assert (result['lane'].diff(dim=1)!=0).all() and result['lane'].shape==(100,COPIES)
    import numpy as np
    from branch_gate_report import contrast
    testcounts=np.broadcast_to(np.array([2,3,4]),(96,5,3))
    ratio=contrast(testcounts)
    assert ratio['equal']['interval']==[2,2] and ratio['equal']['ratio_at_least_two']
    assert ratio['safety']['interval']==[1.5,1.5] and not ratio['safety']['ratio_at_least_two']
    from branch_gate_report import slot_sensitivity
    slots=np.tile(np.arange(20),96*5*3)
    unsafe=np.tile(np.repeat([[1,0],[0,1],[1,1]],20,axis=0),(96*5,1))
    alt=slot_sensitivity(slots,unsafe)
    assert alt['intervals']=={'safety':[1.,1.],'equal':[2.,2.]}
    print('PASS')


if __name__=='__main__':
    torch.set_num_threads(1)
    test()
