import torch
from early_metric import components
torch.set_num_threads(2)
torch.manual_seed(23)
for n in (0,1,4,9):
    y,p=torch.randn(2,n,12)
    a,b=torch.randn(2,12,dtype=torch.float64)
    w=torch.rand(n)
    dt=torch.randint(-10,11,(n,))
    for scale in (None,torch.randn(12,dtype=torch.float64)):
        x=components(y,p,dt,w,(a,b),scale)
        assert x.shape==(n,4)
        v=1. if scale is None else scale
        for i in range(n):
            left=(y[i]-a*dt[i])*v
            right=(y[i]-b*dt[i])*v
            z=p[i].double()*v
            expected=torch.stack((left@right,(left-z)@(right-z),z@z,z@(left+right-2*z)))
            torch.testing.assert_close(x[i],expected*w[i].double().square()/4,rtol=1.e-12,atol=1.e-12)
x=torch.tensor([[1.,2.]])
o=torch.zeros(2,dtype=torch.float64)
out=components(x,x*2,torch.zeros(1),torch.ones(1),(o,o))
assert out.tolist()==[[1.25,1.25,5.,-5.]]
print('prefix, suffix and signed cross term agree with exact vector products')
