"""Verify that the last fit can change probabilities without drawing another training episode."""
import numpy as np
import torch


def check(changes,steps):
    tasks=np.arange(10)%5
    p=np.ones(10)/10
    tables=np.array([p+np.tile([1,-1],5)*j/200 for j in range(len(steps)+1)])
    times=np.array([t for i,t in enumerate(steps) for t in (t-2,t-1,t)])
    at=times*4096+(np.arange(len(times))%4096)
    u=np.tile([.08,.31,.74],len(steps))
    slot=np.zeros_like(at)
    counts=np.zeros_like(tables,dtype=np.int64)
    for j in range(len(steps)):
        sl=slice(3*j,3*j+3)
        slot[sl]=np.searchsorted(tables[j].cumsum(),u[sl],side='right')
        counts[j]=np.bincount(slot[sl],minlength=10)
    expected=np.bincount(tasks,weights=(counts*p/tables).sum(0),minlength=5)
    cut=list(range(3,len(times)+1,3))
    state=dict(after=steps,versions=torch.tensor(tables),reset_offset=cut,tick=steps[-1],
               per_version=torch.tensor(counts),weighted_draws=expected)
    series=dict(ends=steps,q=tables[1:],offsets=[cut],seeds=[74],seed=74)
    def run(s,t=at):
        return changes(tasks,p,tables[0],t,slot,u,s,series)
    assert np.array_equal(run(state),(p/tables).astype(np.float32))
    bad=counts.copy()
    bad[-1,0]=1
    late=at.copy()
    late[-1]+=4096
    for s,t in [(dict(state,tick=steps[-1]+1),at),(dict(state,per_version=torch.tensor(bad)),at),
                (state,late),(dict(state,reset_offset=[*cut[:-1],cut[-1]-1]),at)]:
        try:
            run(s,t)
        except AssertionError:
            continue
        raise AssertionError('bad final draw accepted')
