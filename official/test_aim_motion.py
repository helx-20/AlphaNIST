"""Per-observation axes differ from a single regression on pooled observations."""
import torch
from aim_motion import aligned


def test():
    n=25
    x=torch.zeros(n,8,dtype=torch.double)
    u=x.clone()
    u[:20,0]=.25
    d=x.clone()
    d[:,1]=.5
    d[:,0]=torch.arange(-2,3).double().repeat(5)*.25
    sd=torch.arange(1.,9.,dtype=torch.double)
    all_states,*by_task=aligned(x,d*sd,sd,u,torch.arange(n)//5)
    assert [r['defined'] for r in by_task]==[5,5,5,5,0]
    for k,v in dict(n=25,defined=20,same=8,over=4,parallel2=.1,orthogonal2=.275,
                    motion2=.375,axis_residual2=.15,along=0.,length=.2).items():
        assert abs(all_states[k]-v)<1.e-12,(k,all_states[k],v)
    assert by_task[-1]['parallel2']==0 and by_task[-1]['orthogonal2']==.375
    assert aligned(x,u*sd,sd,u,torch.arange(n)//5)[0]['axis_residual2']==0.
    print('PASS orthogonal, opposite, overshoot, zero direction and nonuniform scales')


if __name__=='__main__':
    test()
