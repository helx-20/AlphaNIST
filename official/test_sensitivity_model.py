"""Single-run operator tests. No remote records are required."""
import torch,math
from sensitivity_model import features,standardized,offsets,basis,targets,Head,objective,MODELS,DIM,predict
from sensitivity_fit import learn,partition


def run():
    torch.set_num_threads(3)
    torch.manual_seed(8919)
    steps=torch.tensor([1,8,9,2,350,70],dtype=torch.int16)
    n=int(steps.sum())
    start,lane,t,left=offsets(steps,n)
    eps=torch.randn(n,8)
    fail=torch.tensor([1.,0.,1.,1.,0.,1.])[lane]
    p=torch.rand(n)
    z=targets(p,fail,left)
    obs=torch.randn(n,169)
    obs[:,159:161]=torch.rand(n,2)*.5
    feat=features(obs[:,:161],t,lane%5)
    assert feat.shape==(n,DIM)
    for i,k in enumerate(steps.tolist()):
        for j in range(k):
            h=int(start[i])+j
            assert (int(lane[h]),int(t[h]),int(left[h]))==(i,j,k-j)
            for f,gap in enumerate((999,1,8)):
                assert z[h,f]==p[h]-(fail[h] if j+gap>=k else p[h+gap])
    new=obs.clone()
    new[:,161:]=eps
    assert torch.equal(feat,features(new[:,:161],t,lane%5))
    # Changing every later state must not affect the current row.
    for r in (1,5,10,20,366):
        new[r+1:]=torch.randn_like(new[r+1:])
        assert torch.equal(feat[:r+1],features(new[:r+1,:161],t[:r+1],lane[:r+1]%5))
        new=obs.clone()
    stats=torch.stack([feat.mean(0),feat.std(0).clamp_min(1.e-5)])
    x=standardized(obs[:,:161],t,lane%5,stats)
    assert x.dtype==torch.float16 and x.abs().max()<=6.
    l=basis(eps,8)
    quad=basis(eps,44)
    assert torch.equal(l,eps) and torch.equal(quad[:,8:16],(eps.square()-1)/math.sqrt(2.))
    assert torch.equal(quad[:,16:],torch.stack([eps[:,i]*eps[:,j] for i in range(8) for j in range(i+1,8)],1))
    b=basis(torch.randn(180000,8),44).double()
    assert b.mean(0).abs().max()<.012 and ((b.T@b)/len(b)-torch.eye(44)).abs().max()<.04
    for idx,(gap,width) in enumerate(MODELS):
        vv=z[:,idx//2]
        a=torch.cat([eps,vv[:,None]],1)
        net=Head(width)
        net.core[-1].weight.data.normal_(0,.1)
        estimate=net(x,p)
        grad=torch.autograd.grad(objective(net,x,p,a),list(net.parameters()))
        reference=(estimate-100.*basis(eps,width)*vv[:,None]).square().sum(1).mean()
        direct=torch.autograd.grad(reference,list(net.parameters()))
        for u,v in zip(grad,direct,strict=True):
            torch.testing.assert_close(u,v,atol=1.e-5,rtol=1.e-4)
    net=Head(1)
    torch.testing.assert_close(predict(net,x,p),p.clamp(1.e-5,1.-1.e-5),atol=1e-6,rtol=1.e-5)
    cpu=torch.device('cpu')
    for width in (1,8,44):
        data=fail if width==1 else a
        state,curve,m=learn(width,cpu,122,[n,9],lambda i,j:(x,p,data) if j==0 else (x[:9],p[:9],data[:9]),
                            'state' if width==1 else 'coefficient',batch=65,hyper=(2,.001))
        assert len(curve)==2 and m==2*(1+math.ceil(n/65))
        assert state['core.6.weight'].abs().max()>0
    ix={k:dict(records=[dict(rows=i+1) for i in range(128)]) for k in ('first','second')}
    groups,sizes=partition(ix)
    assert [len(g) for g in groups]==[64]*4 and sum(sizes)==128*129
    print('PASS offsets, stopping, timing, phi, moments, gradients, training and block partition')


if __name__=='__main__':
    run()
