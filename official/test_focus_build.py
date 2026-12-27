"""Test all sealed builds, directions, outcome independence, and bonus location without a simulator."""
import tempfile
from pathlib import Path
import torch
from focus_build import seal,REPO
from focus_live import ARMS,LINEAR,ranking,direction,ordered,Advice


def test():
    torch.set_num_threads(2)
    torch.manual_seed(164)
    n=256
    x=torch.randn(n,44,dtype=torch.float64)
    x[0]=0
    x[1:21]*=1.e-5
    u,c=direction(x)
    assert not c[:21].any() and c[21:].all()
    assert (u.norm(dim=1)<=.25+1.e-12).all()
    torch.testing.assert_close(u[:21],128*x[:21,:8])
    torch.testing.assert_close(u[21:],.25*torch.nn.functional.normalize(x[21:,:8]))
    p=torch.rand(n,dtype=torch.float64)
    with tempfile.TemporaryDirectory() as folder:
        for tag in ARMS:
            r=Path(folder)/f'renew76{tag}v1'
            proof=seal(REPO,r,True)
            assert proof==seal(REPO,r,False) and proof['tag']==tag
            assert proof['ranking']==ranking(tag)
            y,s=ordered(tag,p,x)
            torch.testing.assert_close(s,1.+1.e6*x.square().sum(1))
            assert torch.equal(y,1.+p*(1.-p) if tag=='riskmean' else s)
            assert y.min()>=1.
            obj=Advice(tag,n,32,'cpu')
            obj.steps=32
            a=torch.randn(32,n,1)
            ref=a.clone()
            obj.extra.normal_()
            obj.apply(a)
            if tag in LINEAR:
                ref[:,:,0]+=obj.extra
            assert torch.equal(a,ref)
            assert obj.export()['active']==(tag in LINEAR)
            print('PASS',tag,len(proof['sha']),proof['ranking'],proof['linear'],proof['bonus'])


if __name__=='__main__':
    test()
