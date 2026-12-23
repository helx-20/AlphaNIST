"""Change the sampling distribution across tasks while keeping the uniform target."""
import numpy as np
import torch

from target_reset import probabilities

# Cost exponent, average the score over all slots in this task.
JOINT={'jointcost':(.5,False),'jointsoft':(.25,False),
       'jointfail':(0.,False),'bytask':(0.,True)}

# Additional settings keep the original four-way protocol immutable.
TASK_STRENGTH={'tasklight':.25,'taskheavy':.75}
ACROSS={**JOINT,**{k:(0.,True) for k in TASK_STRENGTH},'taskstrata':JOINT['bytask']}


def propose(cells,h,method):
    exponent,pool=ACROSS[method]
    assert cells.ndim==1 and h.dtype==torch.float64 and h.shape==(len(cells),3)
    assert ((cells>=0)&(cells<35)).all()
    cost,count,bad=h.T
    assert ((bad>=0)&(bad<=count)&(cost>=count)&(cost<=350*count+1.e-6)).all()
    task=cells.long()%5
    steps,n,f=h.new_zeros((5,3)).index_add_(0,task,h)[task].T
    rate=(bad+32*(f+1)/(n+100))/(count+32)
    length=(cost+32*(steps+640)/(n+10))/(count+32)
    score=rate.sqrt()/length.pow(exponent)
    p,_=probabilities(cells)
    if pool:
        pooled=h.new_zeros(5).scatter_add_(0,task,score)
        score=(pooled/torch.bincount(task,minlength=5))[task]
    tilted=p*score
    alpha=TASK_STRENGTH.get(method,.5)
    q=(1-alpha)*p+alpha*tilted/tilted.sum()
    assert torch.isfinite(q).all() and (q>=(1-alpha)*p).all() and abs(float(q.sum())-1)<1.e-12
    return q


def reference(cells,h,method):
    """Build task shares and conditional laws separately, then add the uniform half."""
    if method=='taskstrata':
        method='bytask'
    task=np.asarray(cells,dtype=np.int64)%5
    cost,n,f=np.asarray(h,dtype=np.float64).T
    tilted=np.empty(len(task))
    p=np.empty(len(task))
    for j in range(5):
        keep=task==j
        total=n[keep].sum()
        prior=(1+f[keep].sum())/(100+total)
        steps=(640+cost[keep].sum())/(10+total)
        rate=(32*prior+f[keep])/(32+n[keep])
        length=(32*steps+cost[keep])/(32+n[keep])
        score=np.sqrt(rate)
        if method=='jointcost':
            score/=np.sqrt(length)
        elif method=='jointsoft':
            score/=np.sqrt(np.sqrt(length))
        else:
            assert method in ('jointfail','bytask','tasklight','taskheavy')
        p[keep]=.2/keep.sum()
        conditional=np.full_like(score,1/keep.sum()) if method in ('bytask','tasklight','taskheavy') else score/score.sum()
        tilted[keep]=score.mean()*conditional
    alpha={'tasklight':.25,'taskheavy':.75}.get(method,.5)
    q=(1-alpha)*p+alpha*tilted/tilted.sum()
    mass=np.bincount(task,weights=q)
    assert (mass>=.2*(1-alpha)-1e-12).all() and (q>=(1-alpha)*p).all() and abs(q.sum()-1)<1.e-12
    np.testing.assert_allclose(np.bincount(task,weights=q*(p/q)),.2,rtol=0.,atol=1.e-12)
    return q
