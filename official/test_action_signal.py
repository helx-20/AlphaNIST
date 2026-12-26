"""Independent step-by-step oracle for both censoring and the eight-action boundary."""
import torch
from action_signal import Contrast,ARMS,middle,BETA,FIELDS
from action_couple import affine


def oracle(adv,m,u,t,i,j):
    left=(32-t)
    def one(k):
        z=next((s for s in range(t,32) if m[s,k]>=0),None)
        return (float(u[k]),8) if z is None else (float(m[z,k]),min(8,z-t+1))
    a,na=one(i)
    b,nb=one(j)
    adv[t:t+na,i,0]+=BETA*(a-b)
    adv[t:t+nb,j,0]-=BETA*(a-b)
    return na+nb


def run():
    torch.manual_seed(772)
    p=torch.tensor([0.,.01,.5,.8,1.])
    y=middle(p)
    assert y[0]==y[-1]==1 and y[2]==1.25 and y.max()==y[2]
    n=1024
    for name,(shared,bonus) in ARMS.items():
        a=Contrast(n,64,'cpu',name)
        for b in (0,1):
            data=torch.randint(-6,2,(32,n)).clamp(min=-1)
            data[:,:4]=-1
            data[0,0],data[31,1]=0,1
            data[1:,0]=1
            data[7,2]=1
            data[8,3]=0
            u=torch.rand(n)
            adv=torch.randn(32,n,1)
            expected=adv.clone()
            count=0
            for t in range(32):
                if t%8==0:
                    src=torch.arange(0,n,2)
                    dst=src+1
                    a.begin(b*32+t,src,dst)
                    if bonus:
                        for i,j in zip(src.tolist(),dst.tolist()):
                            count+=oracle(expected,data,u,t,i,j)
                a.end(32*b+t+1,data[t]>=0,data[t]==1)
            a.apply(adv,u)
            torch.testing.assert_close(adv,expected,rtol=0.,atol=5e-7)
            if bonus:
                assert a.log[b,:,5:7].sum()==count
            else:
                assert not a.log[b,:,[9,12,13]].any()
        z=a.export()
        assert z['rows'].shape==(2,4,len(FIELDS)) and z['tag']==name
        assert (z['rows'][:,:,0]==n//2).all()
    eps=torch.randn(5,8)
    c=torch.tensor([0,1,0,0,0],dtype=torch.bool)
    q=torch.tensor([1,0,2,3,4])
    mu=torch.randn_like(eps)
    sd=torch.rand_like(mu)+.1
    out=affine(mu,sd,eps,q,c)
    assert torch.equal(out[~c],(mu+sd*eps)[~c])
    assert torch.equal(out[1],mu[1]+sd[1]*eps[0])
    print('all pair contrasts, early exit, bootstrap, slots, rank and shared noise verified')


if __name__=='__main__':
    run()
