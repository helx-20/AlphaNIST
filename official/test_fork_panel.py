import torch
from fork_panel import Panel, validate, outcomes


def test():
    p = Panel('cpu', 777)
    ids = torch.arange(9)
    length = torch.tensor([1, 4, 5, 10, 19, 20, 21, 10, 21])
    for tick in range(13,33):
        age = (length-33+tick).remainder(51)
        frame = dict(cell=torch.tensor([0,1,2,3,4,0,1,8,6]),slot=ids+4,age=age,
                     sent=torch.full((9,8),tick),state=torch.full((9,72),tick*10),
                     top=(tick == 32) & (age>0))
        p.push(frame)
    flags = torch.zeros(9,6,dtype=torch.bool)
    flags[:7,2]=True
    flags[5,4]=True  # safety overrides success
    flags[6,2]=False
    flags[6,5]=True  # timeout
    flags[7,0]=True
    flags[8,4]=True
    fault,failed = outcomes(flags)
    assert fault.sum()==1 and torch.equal(torch.where(failed)[0],ids[:7])
    p.collect(32,ids[:7],flags)
    rows,x = p.finish()
    assert rows['hit_1_5'].sum()==6 and not rows['hit_32_20'].any()
    assert rows['eligible_8_10'].tolist()==[False,False,False,True,True,True,True]
    assert len(x['id'])==5+4+2+2+3
    for i,(k,c) in enumerate(zip(x['lead'],x['control'])):
        assert (x['state'][i]==(33-k)*10).all()
        if c:
            assert x['lane'][i]>=7 and not x['tape'][i].any()
        else:
            assert x['tape'][i,:k,0].tolist()==list(range(33-k,33))
            assert (x['path'][i,:k,0]==x['tape'][i,:k,0]*10).all()
    # On the next possible phase, the final action is action 33 and 32 have elapsed.
    p.collect(33,ids[:7],flags)
    assert p.records[-1]['hit_32_5'].sum()==6
    bad = dict(x,age=x['age']+1)
    try:
        validate(rows,bad)
    except AssertionError:
        return
    raise RuntimeError('off-by-one not rejected')


if __name__ == '__main__':
    test()
    print('PASS')
