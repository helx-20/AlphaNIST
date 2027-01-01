"""Check weighting, the doubled batch layout and RNG conservation on CPU."""
import torch
from types import SimpleNamespace
from clean_double_select import book,ARMS
import clean_double_hook as h


def suite():
    g=torch.Generator().manual_seed(852347)
    saved=torch.get_rng_state()
    for n in (8,64,128,4096):
        for k in range(5):
            x=torch.randn(2,n,generator=g,dtype=torch.float64).square()
            if k==1:x.fill_(1)
            if k==2:x[:,::2]=0
            if k==3:x[1].fill_(0);x[1,1]=1.e6
            if k==4:x[:,1:]*=1.e-12
            d,err=book(x[0],x[1],41822+31*k+n)
            assert tuple(d)==ARMS and err[:,2].max()<1.e-7
            for name,(m,w) in d.items():
                assert m.shape==(20,n//4)
                for row in m:assert row.unique().numel()==n//4
                count=torch.bincount(m.flatten(),minlength=len(w))
                assert count.min()>=1 and count.max()<=20
                if name=='same':assert (count==5).all()
                if name=='equal':assert (count==2).sum()==(count==3).sum()==n
                y=torch.randn(len(w),7,generator=g,dtype=torch.float64)
                act=(y[m]*w[m,None]).mean((0,1))
                torch.testing.assert_close(act,y.mean(0),rtol=0,atol=2.e-7)
                if name=='prefix':
                    # Only complete blocks of 20 rows sharing the same quota use regular patterns.
                    # Assert the tail is bitwise identical to the cyclic schedule.
                    eligible=torch.zeros_like(count,dtype=torch.bool)
                    prior=d['double'][0]
                    for side in (0,1):
                        seed=41822+31*k+n+1+3*side
                        rank=side*n+torch.randperm(n,generator=torch.Generator().manual_seed(seed))
                        for freq in count[rank].unique():
                            row=rank[count[rank]==freq]
                            eligible[row[:20*(len(row)//20)]]=True
                    tail=~eligible[m]
                    assert torch.equal(prior[tail],m[tail])
                    inc=torch.zeros_like(count)
                    for t,row in enumerate(m,1):
                        inc[row]+=1
                        assert ((20*inc[eligible]-count[eligible]*t).abs()<20).all()
                h.N=n
                idx=torch.arange(n*2)
                def dummy(which):
                    return {z:idx[which*n:(which+1)*n] for z in [0,1,'actions','observations','returns']}
                h.HOLD.update(a=dummy(0),b=dummy(1))
                for j,z in enumerate(h.batches(SimpleNamespace(Batch=SimpleNamespace),m,w)(4,5)):
                    for b in (z.actions,z.observations,z.returns,*z.old_distribution_params):
                        assert torch.equal(b,m[j])
                    assert torch.equal(z.loss_weight,w[m[j]])
                h.HOLD.clear()
    assert torch.equal(saved,torch.get_rng_state())
    print('CPU 100 schedules, 2000 batches')


if __name__=='__main__':
    suite()
