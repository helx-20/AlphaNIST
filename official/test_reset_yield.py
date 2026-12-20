import torch
from reset_yield import proposal, project

for mode in ('uniform','beta3','top10_mix'):
    p=torch.ones(20,dtype=torch.float64)
    torch.testing.assert_close(proposal(p,mode),p/20)
    p[:3]=2
    q=proposal(p,mode)
    assert q.min()>0 and abs(q.sum()-1)<1e-10 and q[0]==q[2]
    y=(p==2).double()
    x=p*10
    torch.testing.assert_close((q*y/(len(q)*q)).sum(),y.mean())
    if mode=='top10_mix':
        assert abs(q[:3].sum()-.575)<1e-10
report=project({'a':(p,y,x),'b':(p,1-y,x*2)})
assert abs(report['uniform']['fail_per_10k']-1e4/(3*x.mean().item()))<1e-8
