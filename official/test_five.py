import torch
from five import rates


def test_dispatch():
    torch.manual_seed(42)
    n=100
    local=torch.arange(n)%5
    f={k:torch.randn(n,3)*.02 for k in ['obj_in_ee','rel_pos','ee_pos','obj_pos','align_pos','grasp_pos']}
    for k in ['ee_quat','rel_quat','obj_in_ee_quat']:
        f[k]=torch.nn.functional.normalize(torch.randn(n,4))
    f.update(succ=torch.zeros(n,dtype=torch.bool),act=torch.randn(n,8),rel_tilt=torch.rand(n),grip_q=torch.rand(n)*.015)
    safety=(local>0)&(local<4)
    def check():
        v=.04*rates(f,local,torch.zeros_like(safety))
        w=.04*rates(f,local,torch.ones_like(safety))
        torch.testing.assert_close(v-w,safety.float()*.5)
        return v
    v=check()
    assert ((v>=0)&(v<=torch.tensor([.000875,.004,.004,.004,.0008])[local]+1e-8)).all()
    f['succ'].fill_(True)
    torch.testing.assert_close(check(),torch.tensor([1.005,1.01,1.01,1.01,1.])[local])


if __name__=='__main__':
    test_dispatch()
