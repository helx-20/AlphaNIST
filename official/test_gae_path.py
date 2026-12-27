import torch
from gae_path import operators,transform,block,RHO,LAM
from test_hermite_path import Mini


def direct(a,t):
    out=[]
    for lam in LAM:
        vals=[]
        for i in reversed(range(len(a))):
            u=a[i].double()
            if i+1<len(a) and t[i]!=31:
                u=u-RHO*a[i+1].double()+.995*lam*vals[-1]
            vals.append(u)
        out.append(torch.stack(vals[::-1]))
    return torch.stack(out)


def test():
    mat=operators('cpu')
    z=torch.arange(32)
    masks=torch.stack([(z>=i)&(z<=j) for i in range(32) for j in range(i,32)])
    x=torch.randn(len(masks),32)
    a=transform(x,masks,mat)
    assert torch.equal(a[0],x*masks)
    for i,(u,k) in enumerate(zip(x,masks,strict=True)):
        torch.testing.assert_close(a[:,i,k],direct(u[k],z[k]).float())
    actor=Mini().eval()
    p=sum(v.numel() for v in actor.parameters())
    sd=actor.distribution.std_param
    g=[]
    obs=[]
    spans=[1,90,64,14,42,173,350]
    for n,phase in zip(spans,[31,0,30,15,9,4,22],strict=True):
        r=torch.randn(n,2482)
        r[:,-3]=torch.arange(n)
        r[:,-2]=(torch.arange(n)+phase)%32
        mu=actor(dict(policy=r[:,:150].clone(),perception=r[:,150:2454].clone()))
        r[:,2462:2470]=mu.detach()
        r[:,2470:2478]=sd.detach()
        r[:,2454:2462]=mu.detach()+torch.randn(n,8)*sd.detach()
        lp=-torch.distributions.Normal(mu,sd).log_prob(r[:,2454:2462]).sum(1)
        values=direct(r[:,-1],r[:,-2])
        def grad(q):
            force=torch.autograd.grad((lp*q).sum(),actor.parameters(),retain_graph=True)
            return torch.cat([v.flatten() for v in force])
        g.append(torch.stack([grad(v) for v in values]))
        obs.append(r)
    tape=dict(span=torch.tensor(spans),rows=torch.cat(obs))
    w=torch.rand(len(g)).double()+.1
    x=torch.stack(g).double()
    dt=tape['span'][:,None,None]
    centers=torch.randn(2,3,p,dtype=torch.double)*.002
    scale=torch.rand(p,dtype=torch.double)
    left,right=[w[:,None,None]*(x-dt*v) for v in centers]
    truth=torch.stack(((left*right).sum(2),(left*right*scale.square()).sum(2)),1)
    line,total=block(actor,tape,w,truth[:,:,0],centers[:,0],scale,centers,paths=4)
    assert line['gap']<.0001 and line['steps']==sum(spans)
    torch.testing.assert_close(total,(w[:,None,None]*x).sum(0),rtol=.00005,atol=.00015)
    torch.testing.assert_close(torch.tensor(line['variance'],dtype=torch.double),truth.sum(0),rtol=.00005,atol=.0001)
    try:
        block(actor,tape,w,truth[:,:,0]*1.002,centers[:,0],scale,centers,paths=4)
    except AssertionError:
        pass
    else:
        raise AssertionError('wrong reference')
    print('GAE_PATH_OK')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(2747)
    test()
