"""Check clipping boundaries, grading before action, reciprocal weights and both centered products."""
import torch
from twin_credit import common,opposite,gram,TwinScores


def events():
    t=352
    n=4096
    lanes=torch.tensor([0,1,0,2,3,4])
    when=torch.tensor([t]*2+[t+8]*2+[t+16]*2)
    age=torch.tensor([8]*2+[16]*2+[41]*2)
    running=torch.ones(6,dtype=torch.bool)
    half=torch.tensor([True,False,True])
    adv=torch.arange(32*n).float().reshape(32,n)
    mean=torch.zeros(32,n,8)
    std=torch.full_like(mean,.5)
    mean[1,1,7]=.5
    mean[2,1,7]=torch.nextafter(torch.tensor(.5),torch.tensor(1.))
    mean[3,0,6:]=.5
    done=torch.zeros(32,n,dtype=torch.bool)
    done[3,1]=True
    done[10,0]=True
    done[16,3]=True
    p,s,g,a,r=common(t,when,age,lanes,running,done,half,adv,(mean,std))
    assert p.tolist()==[0]*4+[2] and g.tolist()==[0,1,2,2,0] and s.tolist()==[0,1,2,3,16]
    assert torch.equal(r['raw'],a) and a[-1].tolist()==[16*n+3,16*n+4]
    for j,expected in enumerate(([0,1,12,13],[2,3],[4,5])):
        sides,c,k=opposite(lanes,p,s,g,a,j)
        assert k==list(expected)
        for ix,key in enumerate(k):
            mask=(p==key//6)&(g==j)
            z=torch.zeros(32)
            z[s[mask]]=a[mask,1-key%2]
            assert torch.equal(z,c[ix]) and sides[ix]==lanes[2*(key//6)+key%2]
    running[1]=False
    done.zero_()
    p,s,g,*_=common(t+32,when,age,lanes,running,done,half,adv,(mean,std))
    assert p.tolist()==[2]*32 and (g==1).all()
    running.zero_()
    assert common(t+64,when,age,lanes,running,done,half,adv,(mean,std)) is None
    assert opposite(lanes,p,s,g,a[:0],0)[1].shape==(0,32)


def products():
    torch.manual_seed(847)
    n,d=5,17
    rand=lambda *shape:torch.randn(*shape,dtype=torch.double)
    h=rand(2,d)
    y=rand(n,d)
    z=rand(n,3,d)
    w=torch.arange(1,n+1).float()/3
    scale=rand(d).abs()
    dt=torch.arange(40,40+n)
    g=gram(y,z,dt,w,h,scale)
    assert g.shape==(n,2,4,4)
    assert torch.equal(g,g.transpose(2,3))
    for a in range(n):
        for j,v in enumerate((1.,scale)):
            for b in torch.cat((torch.eye(4,dtype=torch.double),rand(10,4))):
                lhs=b@g[a,j]@b
                x=[(b[0]*(y[a]-dt[a]*c)+b[1:]@z[a])*v*w[a].double()/2 for c in h]
                torch.testing.assert_close(lhs,x[0]@x[1],rtol=1e-11,atol=1e-11)


if __name__=='__main__':
    events()
    products()
    print('twin terminal boundaries, pre-action groups, opposite raw advantages and double centering OK')
