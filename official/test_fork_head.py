import torch
from fork_head import fit_xy,representation,solve,predict_xy,merit,forecast


def fixture():
    torch.manual_seed(71)
    net=dict(mu=torch.zeros(294),sd=torch.ones(294))
    for i,k,n in ((0,294,256),(2,256,256),(4,256,3)):
        net[f'layers.{i}.weight']=torch.randn(n,k)*.08
        net[f'layers.{i}.bias']=torch.randn(n)
    return net


def main():
    torch.set_num_threads(2)
    net=fixture()
    obs=torch.randn(180,294)
    val=torch.rand(180)
    age=torch.arange(180)
    x=representation(net,obs,val,age)
    assert torch.equal(x,representation(net,obs,val,age.clamp(32,128)))
    y=torch.stack([1.+val,100.-age.float()/2],1).double()
    y[0,0]=-2.
    params=fit_xy(x,y)
    assert params['coef'].shape==(268,2)
    z=forecast(dict(model=net,params=params),obs,val,age)
    assert z.isfinite().all() and z.min()>0 and z[:,1].max()<350.
    assert torch.allclose(z.mean(0),y.mean(0),rtol=2.e-7,atol=2.e-7)
    rep=fit_xy(x,y*torch.tensor([4.,.1]))
    assert torch.allclose(params['coef'],rep['coef'],atol=1.e-8,rtol=1.e-7)
    flat=torch.zeros_like(x)
    const=fit_xy(flat,y)
    assert torch.equal(predict_xy(const,flat),y.mean(0).expand_as(y))
    est=torch.tensor([[2.,1.],[2.,8.],[2.,32.],[4.,16.]],dtype=torch.double)
    m=merit(est,torch.tensor([.5,1.,2.,1.]))
    assert m.tolist()==[.0625,.25,.25,.25]
    try:
        solve(x,-y[:,0])
        raise ValueError('negative mean accepted')
    except AssertionError:
        pass
    print('signed arithmetic means, rescaling, duration floor, single birth-weight square and age limits passed')


if __name__=='__main__':
    main()
