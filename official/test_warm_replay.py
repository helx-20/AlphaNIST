"""Cover ordering, terminal conventions and undetected reset errors on CPU."""
import tempfile
from pathlib import Path
import torch
from warm_replay import WIDTH, completed, indices, pack, load


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('bad record accepted')


def test():
    # A short second lane restarts twice before the first one ends.
    tickets=torch.tensor([[0,1],[0,2],[0,2],[0,3]])
    age=torch.tensor([[0,0],[1,0],[2,1],[3,0]])
    slots=torch.tensor([[0,2],[0,1],[0,1],[0,1]])
    flags=torch.zeros(4,2,6,dtype=torch.bool)
    flags[0,1,4]=True
    flags[2,1,2]=True
    flags[2,1,4]=True
    flags[3,0,4]=True
    rows=completed(tickets,age,slots,flags,3)
    assert rows['failed'].tolist()==[False,False,True]
    assert rows['length'].tolist()==[4,1,2]
    assert indices(rows,tickets,age,slots,1,3).tolist()==[1,3,5]
    reject(lambda:completed(tickets,age,slots,flags,4))
    shifted=age.clone()
    shifted[2,0]=1
    reject(lambda:indices(rows,tickets,shifted,slots,0,1))
    bad=tickets.clone()
    bad[0,0]=2
    reject(lambda:indices(rows,bad,age,slots,0,1))
    transient=slots.clone()
    transient[1,1]=2
    reject(lambda:indices(rows,tickets,age,transient,0,3))
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        x=torch.arange(8*WIDTH).float().view(4,2,WIDTH)
        result=pack(path,[list(t) for t in (tickets,age,slots,flags)],x,3,torch.arange(5),{})
        assert result['steps']==[4,2,1,0,0] and result['unsafe']==[0,1,0,0,0]
        assert result['simultaneous']==[0,1,0,0,0]
        assert load(path/'index.pt')['summary']==result
        assert torch.equal(load(path/'x-000000.pt'),x.view(-1,WIDTH)[[0,2,4,6,1,3,5]])
    t=torch.arange(4).expand(350,4)
    a=torch.arange(350)[:,None].expand_as(t)
    z=torch.zeros(350,4,6,dtype=torch.bool)
    z[-1,:,5]=True
    z[-1,1:3,4]=True
    z[-1,2:,3]=True
    result=completed(t,a,t,z,4)
    assert result['safety'].tolist()==[False,False,True,True]
    assert result['timeout'].tolist()==[True,False,False,False]
    z[-1,0,0]=True
    reject(lambda:completed(t,a,t,z,4))
    z[-1,0,0]=False
    z[318,2,5]=True
    reject(lambda:completed(t,a,t,z,4))
    print('WARM_REPLAY_OK')


if __name__=='__main__':
    test()
