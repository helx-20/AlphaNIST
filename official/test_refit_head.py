"""Pin the targets, error bounds, admission ties, and the frozen encoder."""
import torch
from refit_head import extend,fields,scores
from refit_panels import labels,top,price_count
from fork_head import representation,forecast


def check():
    torch.manual_seed(857)
    n=24
    age=torch.tensor([0,8,16,24,25,32,35,64,112,128,150,349]*2)
    x=torch.randn(n,294)
    v=torch.randn(n)
    data={'mu':torch.zeros(294),'sd':torch.ones(294)}
    for k,f,m in [(0,294,256),(2,256,256),(4,256,3)]:
        data['layers.'+str(k)+'.weight']=torch.randn(m,f)/f**.5
        data['layers.'+str(k)+'.bias']=torch.randn(m)
    w=torch.rand(n)+.2
    orig=representation(data,x,v,age)
    ext=fields(data,x,v,age)
    assert torch.equal(ext[age>=32],orig[age>=32])
    assert torch.equal(ext[:,0:-5],orig[:,0:-5]) and torch.equal(ext[:,-3:],orig[:,-3:])
    assert torch.equal(ext[:,-5],age.clamp(8,128)/128)
    assert torch.equal(ext[:,-4],ext[:,-5]**2)
    h=dict(model=data,params=dict(mu=torch.zeros(267),sd=torch.ones(267),
          coef=torch.randn(268,2,dtype=torch.double)/100,scale=torch.tensor([1.e3,30.])))
    z,p=scores(h,h,x,v,age,w)
    assert torch.equal(forecast(h,x,v,age),z[:,0]) and torch.equal(p[age>=32,0],p[age>=32,1])
    pool=torch.arange(30).flip(0)
    price=torch.ones(30)
    old,tie=top(pool,price)
    assert tie and torch.equal(old,pool[:24])
    price[:7]=2.
    c=price_count(pool,price,old,torch.cat([old,torch.tensor([3])]))
    assert c['overlap']==18 and c['missing']==5 and c['blocked']==0
    c=price_count(pool,price-1.,old,old)
    assert c['overlap']==1 and c['blocked']==17 and c['missing']==6
    assert not top(pool[:0],price)[1]
    r=dict(at=16,forks=[[1,3,0,.5,2,4,2.,7],[2,4,0,2.,3,6,-2.,7]],
           credit={'raw':dict(columns=['full','suffix','prefix','cross'],
                              values=[[2.,.5,2.,-.5],[-2.,-3.,.5,.5]])})
    x,y=labels(r,1)
    assert torch.equal(y,torch.tensor([[2.,3.],[-.75,4.5]]))
    r['at']=32
    try:
        labels(r,1)
    except AssertionError:
        pass
    else:
        raise AssertionError('prefix at a segment boundary')
    assert torch.equal(labels(r,0)[1][:,0],torch.tensor([8.,-.5]))
    print('Suffix labels, signs, clipped ages, stable ties, unsupported sources and legacy equivalence OK')


if __name__=='__main__':
    torch.set_num_threads(2)
    check()
