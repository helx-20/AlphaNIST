from copy import deepcopy
import numpy as np
import torch
import torch.nn.functional as F
from peak_refresh import update,cost,BATCH,LR,ARMS,signature
from peak_refresh_check import assess
from state_risk import Risk


def test():
    torch.set_num_threads(2)
    torch.manual_seed(7393)
    n=2*BATCH
    old=Risk(3)
    x=torch.randn(n,294)
    y=torch.randint(3,(n,))
    hit=torch.rand(n)>.6
    perm=torch.randperm(n)
    ref=signature(old.state_dict())
    # P(success,peak), P(success,quiet), P(safety), P(timeout) sum to one exactly in real arithmetic.
    h=old.layers[:4](x.clamp(-10,10))
    e=torch.randn(257)*.03
    a=(h@e[:-1]+e[-1]).sigmoid()
    p=old(x).softmax(1)
    joint=torch.stack([p[:,0]*(1-a),p[:,0]*a,p[:,1],p[:,2]],1)
    assert torch.allclose(joint.sum(1),torch.ones(n))
    expected=joint[torch.arange(n),torch.where(y==0,hit.long(),y+1)]
    assert torch.allclose(cost(old,x,y,hit,'joint',e),-expected.log(),atol=5.e-7)
    want=F.cross_entropy(old(x),torch.where(hit,1,y),reduction='none')
    assert torch.equal(cost(old,x,y,hit,'dense',None),want)
    assert torch.equal(cost(old,x,y,~hit,'base',None),F.cross_entropy(old(x),y,reduction='none'))
    saved=torch.get_rng_state()
    nets={k:update(old,x,y,hit,perm,k)[0] for k in ARMS}
    assert torch.equal(saved,torch.get_rng_state()) and ref==signature(old.state_dict())
    assert len(set(signature(v.state_dict()) for v in nets.values()))==3
    raw=deepcopy(old)
    opt=torch.optim.Adam(raw.parameters(),lr=LR)
    for i in perm.split(BATCH):
        ce=F.cross_entropy(raw(x[i]),y[i],reduction='none')
        loss=(ce*torch.ones_like(ce)).sum()/BATCH
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert signature(raw.state_dict())==signature(nets['base'].state_dict())
    for k in ARMS:
        a=update(old,x,y,hit,perm,k)[0]
        assert signature(a.state_dict())==signature(nets[k].state_dict())
    m=2000
    v={'task':np.repeat(np.arange(5),m//5),'y':y[:m].numpy(),'contact':y[:m].numpy()==1,
       'n':np.ones(m)*77,'any':hit[:m].numpy()}
    r=assess(nets,x[:m],v,np.arange(m)//2,v['task'],111)
    assert r['paired']['units']==1000 and r['paired']['blocks']==5
    assert set(r['paired']['items'])=={'dense_failure','dense_contact','joint_failure','joint_contact'}
    print('Joint law, preserved old update, fixed inputs, re-fit and four paired contrasts passed')


if __name__=='__main__':
    test()
