"""The tracker reads rollout tensors, leaves RNG untouched and uses pooled variances."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace as Obj
import json
import math
import torch

from warm_monitor import Tracker,pool,read


def exercise():
    y=torch.arange(6.).view(2,3,1)
    v=y.square()/5.
    a=torch.zeros(2,3,8)
    a[0,0,:2]=-1.1
    a[1,0,0]=1.
    a[1,1,-1]=2.
    actor=Obj(state_dict=lambda:{'distribution.std_param':torch.arange(1.,9.)})
    rng=torch.random.get_rng_state()
    stream=StringIO()
    with redirect_stdout(stream):
        for rank in range(2):
            t=Tracker(66+rank,torch.ones(7))
            data=Obj(actions=a.clone(),values=v.clone(),returns=y+rank)
            for j in range(200):
                t.collect(data)
                t.after(32*(j+1),actor,({'value':.25+rank},{}))
            assert torch.equal(data.actions,a) and torch.equal(data.values,v) and torch.equal(data.returns,y+rank)
            assert t.count==0 and not t.totals.any() and t.loss==0.
    assert torch.equal(torch.random.get_rng_state(),rng)
    entries=[json.loads(row.split(' ',1)[1]) for row in stream.getvalue().splitlines()]
    assert len(entries)==4 and entries[1]['update']==200
    rows=[entries[i] for i in (0,2)]
    r=pool(rows)
    target=torch.cat([y,y+1]).double()
    error=target-torch.cat([v,v]).double()
    expected=1-(error.var()/target.var()).item()
    assert math.isclose(r['explained_variance'],expected,abs_tol=1.e-10)
    assert r['above']==200 and r['over_fraction']==1/6 and r['actions']==1200
    assert r['arm_std']==4 and r['gripper_std']==8 and r['value_loss']==.75
    for row in entries:
        row['actions']=32*4096*100
    fake=['WARM_TRACE '+json.dumps(row) for row in entries]
    assert [a['update'] for a in read(fake,2)]==[100,200]
    try:
        read(fake[:-1],2)
    except AssertionError:
        pass
    else:
        raise AssertionError('incomplete rank not detected')


if __name__=='__main__':
    exercise()
    print('WARM_MONITOR_OK')
