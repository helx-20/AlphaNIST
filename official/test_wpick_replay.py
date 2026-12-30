"""Full synthetic round trip through the learner boundary and the independent replay."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch
import numpy as np
import test_packet_rollout as baseline
import packet_rollout as original
import wpick_rollout as w
from wpick_replay import verify_step,correct
from wpick_begin import checked


def rejected(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('corruption accepted')


def test():
    torch.set_num_threads(1)
    raw=[]
    base=w.manifest
    def capture(bank,step,r):
        raw.append(bank['weights'].reshape(4,64,32).transpose(1,2).reshape(128,64).numpy().copy())
        return base(bank,step,r)
    with ExitStack() as c:
        for mod in (original,w):
            c.enter_context(patch.object(mod,'N',64))
        c.enter_context(patch.object(w,'indices',lambda a,j:original.indices(a,j,64)))
        c.enter_context(patch.object(baseline,'pr',w))
        c.enter_context(patch.object(w,'manifest',capture))
        c.enter_context(patch.object(torch.cuda,'get_rng_state',torch.get_rng_state))
        rows=baseline.trial('focus',Path(c.enter_context(TemporaryDirectory())))
    for step,(row,z) in enumerate(zip(rows,raw,strict=True),1):
        g,by=verify_step(row,'focus',0,step,64)
        assert np.array_equal(np.bincount(g.ravel()),by.sum((1,2)))
        fixed=correct(row,z,64)
        assert fixed.shape==(128,64)
        for k in ('pi','ids','aux','groups'):
            x=row[k].clone()
            x.flatten()[0]=0 if k=='pi' else -1
            rejected(verify_step,{**row,k:x},'focus',0,step,64)
        rejected(verify_step,row,'shuffle',0,step,64)
        rejected(verify_step,row,'focus',1,step,64)
        rejected(verify_step,{**row,'offset':1.},'focus',0,step,64)
        for k in ('mass','weight','original','square','maximum','fixed'):
            rejected(correct,{**row,k:0},z,64)
        z[0,0]=2.5
        rejected(correct,row,z,64)
    for wrong in (False,True):
        events=[]
        fix=dict(before=list(range(32)),after=list(range(1,33)),update=900,actions=[20]*32)
        guard=checked(lambda *x:events.append(x),[dict(fix,seed=i) for i in (80,81)])
        for t in range(32):
            guard('GROW_ACTION',80,t,t,t+1+int(wrong and t==31),20)
        try:
            guard('GROW_BEFORE_UPDATE',80,900)
            assert not wrong
        except RuntimeError:
            assert wrong
        assert events[-1][0]==('PACKET_STREAM_MISMATCH' if wrong else 'PACKET_STREAM_OK')
    print('W learner, reweighted replay, stream guard and 28 rejection checks passed')


if __name__=='__main__':
    test()
