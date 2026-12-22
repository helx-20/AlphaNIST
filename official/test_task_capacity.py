"""Independent budget, reset mass and disabled-task checks for partial forks."""
import numpy as np
import torch

from five import TASKS
from score_split import State,choose,rule
from search_trial import Trial
from task_capacity import CAPS,room_by_task


def check(name,counts,denom,seed,blank=None):
    # Include several very high priority lanes per task for ample demand.
    ids=torch.arange(5)
    task=torch.cat((ids.repeat(4),ids.repeat_interleave(torch.tensor(counts))))
    age=torch.cat((torch.ones(20,dtype=torch.long),torch.zeros(sum(counts),dtype=torch.long)))
    n=len(task)
    score=torch.full((n,),.8)
    silent=torch.tensor(denom)[task]==0
    score[silent]=1.
    if blank is not None:
        score[task==blank]=0.
    w=torch.ones(n)
    origin=torch.arange(n)
    state=State(n,'cpu',name)
    rng=torch.Generator().manual_seed(seed)
    initial=rng.get_state()
    plan=state.plan(task,age,score,rng)
    final=rng.get_state()
    rng.set_state(initial)
    direct=choose(task,age,state.path,score,rng,state.cut,state.ordinal,name)
    assert all(torch.equal(a,b) for a,b in zip(plan,direct))
    assert torch.equal(final,rng.get_state())
    rng.set_state(initial)
    fresh=torch.where(age==0)[0]
    ordered=fresh[torch.randperm(len(fresh),generator=rng)]
    assert torch.equal(final,rng.get_state())
    assert plan.resets.tolist()==counts
    expected=[m//v if v else 0 for m,v in zip(counts,denom)]
    np.testing.assert_array_equal(room_by_task(np.array([counts]),list(denom))[0],expected)
    if blank is not None:
        expected[blank]=0
    assert plan.granted.tolist()==expected
    assert len(plan.dst)==sum(expected)
    assert torch.equal(task[plan.src[plan.owner]],task[plan.dst])
    assert not silent[plan.dst].any() and not silent[plan.src].any()
    assert ((plan.required>0)==torch.tensor([t!=blank for t in range(5)])).all()
    for t,k in enumerate(expected):
        selected=ordered[task[ordered]==t][:k]
        assert torch.equal(selected,plan.dst[task[plan.dst]==t])
    state.transfer(task,w,origin,plan)
    assert (state.path[silent]==1).all() and (w[silent]==1).all()
    assert torch.equal(origin[silent],torch.arange(n)[silent])
    # Check all surviving reset weights before PPO normalization.
    for t,m in enumerate(counts):
        keep=(task==t)&(origin>=20)
        assert int(keep.sum())==m-expected[t]
        assert abs(float(w[keep].sum())-m)<1e-5
        for parent in range(t,20,5):
            assert abs(float(w[origin==parent].sum())-1.)<1e-6
    state.reset(torch.ones(n,dtype=torch.bool))
    assert (state.path==1).all() and (state.base==1.).all()


def run():
    torch.set_num_threads(1)
    assert TASKS==('gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45')
    spec={'exceptplug':[4]*4+[0], 'lowplug':[4]*4+[8],
          'onlyplug':[0]*4+[4], 'eighth':[8]*5}
    assert tuple(spec)==tuple(CAPS)
    for m,v in spec.items():
        assert rule(m)==(v,True)
        assert Trial(m,966,36).arm=='tree' and Trial(m,110,1000).arm=='tree'
        a=[0,3,4,7,8]
        for i in range(5):
            check(m,a[i:]+a[:i],v,5+i)
            # Unused room cannot be taken by another task.
            check(m,[28]*5,v,90+i,i)
        check(m,[0]*5,v,100)
    print('TASK_CAPACITY_OK')


if __name__=='__main__':
    run()
