import torch
from adaptive_reset import high_risk,mix,record
from reset_yield import proposal

torch.manual_seed(53)
for dtype in (torch.float32,torch.float64):
    cells=torch.arange(8192)%35
    score=torch.randint(0,15,cells.shape).to(dtype)
    tasks,high=high_risk(cells,score)
    for base in (torch.ones_like(score),torch.rand_like(score)+.001):
        q,w=mix(base,tasks,high)
        assert (w>0).all() and (w<=2).all()
        torch.testing.assert_close(q*w,base)
        for t in range(5):
            m=tasks==t
            torch.testing.assert_close(q[m].sum(),base[m].sum())
            if (base==1).all():
                torch.testing.assert_close(q[m]/q[m].sum(),proposal(score[m].double(),'top10_mix').to(dtype))
    j=int(high.argmax())
    slots=torch.tensor([j,j,14,3])
    old=w[slots].clone()
    saved=old.clone()
    ids=torch.tensor([1,3])
    _,new=mix(base.flip(0),tasks,high)
    record(saved,slots,ids,new)
    torch.testing.assert_close(saved[ids],new[slots[ids]])
    torch.testing.assert_close(saved[::2],old[::2])
    assert saved[0]!=saved[1]
print('PASS')
