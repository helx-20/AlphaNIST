"""Audit births and terminals independently of recorded age counters."""
import numpy as np
import torch
from stream_read import Journal,FULL,FIRST,STOP,END


def run():
    boundaries=[0,200,351,352,355,400,415,416,500,730]
    t=torch.tensor(boundaries).repeat_interleave(FULL)
    lane=torch.arange(FULL).flip(0).repeat(len(boundaries))
    u=torch.rand(len(t),generator=torch.Generator().manual_seed(63),dtype=torch.double)
    cdf=np.arange(1,13)/12.
    w=np.arange(1,13)/12.
    tasks=np.arange(12)%5
    s=np.searchsorted(cdf,u.numpy(),side='right')
    z=dict(resets=torch.stack([t*FULL+lane,torch.from_numpy(s)],1),uniforms=u,order=lane[:FULL],
           initial_task=torch.from_numpy(tasks[s[:FULL][::-1]]),origin=torch.from_numpy(w[s[:FULL][::-1]]))
    j=Journal(z,(cdf,w,tasks))
    assert j.window.sum()==4*FULL
    assert j.clocks(j.window).sum()==64*FULL
    assert np.array_equal(j.clocks(j.window)[:4],[3,45,15,1])
    assert (j.start[j.at(354,j.pool)]==352).all()
    assert (j.end[j.at(354,j.pool)]==355).all()
    assert (j.start[j.at(355,j.ref)]==355).all()
    assert (j.start[j.at(415,j.pool)]==415).all()
    assert not j.window[j.at(416,j.pool)].any()
    z['resets'][5,1]+=1
    try:
        Journal(z,(cdf,w,tasks))
    except AssertionError:
        pass
    else:
        raise AssertionError('incorrect slot accepted')


if __name__=='__main__':
    run()
    print('Boundaries of the continuous cohort and inverse-CDF tape passed')
