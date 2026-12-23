"""Joint resampling of fixed evaluation slots across paired training runs."""
import numpy as np

from fixed_five import SEEDS,TASKS
from search_scoring import contrasts


def decide(nets,lower):
    assert len(nets)==2 and np.isfinite(lower)
    return all(n>0 for n in nets) and lower>0.


def effects(ys,slots,*,reps=5000):
    # The leading dimension is bank, then task, then repeated trials.
    assert slots.shape==(5,5,4096) and slots.dtype.kind in 'iu'
    assert set(ys)=={'c1','m1','c2','m2'}
    observed={m:np.asarray(v) for m,v in ys.items()}
    for v in observed.values():
        assert v.shape==slots.shape and np.isin(v,[0,1]).all()
    pairs=[]
    counts={}
    diffs=[]
    for m,v in observed.items():
        counts[m]=dict(success=int(v.sum()),macro=float(v.mean()),
                       by_task=v.sum(axis=(0,2)).tolist(),by_bank=v.sum(axis=(1,2)).tolist())
    for i in (1,2):
        diff=observed[f'm{i}'].astype(np.int8)-observed[f'c{i}'].astype(np.int8)
        diffs.append(diff)
        wins,losses=[int((diff==s).sum()) for s in (1,-1)]
        assert wins-losses==int(diff.sum())
        pairs.append(dict(wins=wins,losses=losses,net=wins-losses,by_task=diff.sum((0,2)).tolist(),
                          by_bank=diff.sum((1,2)).tolist()))
    total=diffs[0]+diffs[1]
    # A common test slot is drawn once per replicate and applied to all four
    # policies. Resampling the two training comparisons separately breaks this.
    matrix=np.stack([*diffs,total*.5],axis=-1)
    result=contrasts(matrix,slots,['first','second','pooled'],reps=reps)
    for key,pair in zip(('first','second'),pairs,strict=True):
        assert abs(result[key]['macro']['pp']-100*pair['net']/slots.size)<1.e-10
    net=[p['net'] for p in pairs]
    estimate=result['pooled']['macro']
    assert abs(estimate['pp']-100*sum(net)/(2*slots.size))<1.e-10
    leave=[100.*(sum(net)-int(total[j].sum()))/(2*4*5*4096) for j in range(len(SEEDS))]
    assert abs(np.mean(leave)-estimate['pp'])<1.e-10
    return dict(counts=counts,pairs=pairs,trials_per_arm=2*slots.size,net=sum(net),
                by_task=total.sum((0,2)).tolist(),by_bank=total.sum((1,2)).tolist(),
                contrasts=result,leave_one_bank_out_pp=leave,bootstrap=reps,
                tasks=list(TASKS),seeds=list(SEEDS),
                passed=bool(decide(net,estimate['interval'][0])))


def check_result(r,totals,ys,slots):
    """Rebuild every paired estimate from observations before releasing a repeat."""
    assert r==effects(ys,slots)
    assert r['bootstrap']==5000 and r['seeds']==list(SEEDS) and r['tasks']==list(TASKS)
    assert set(r['counts'])==set(totals)=={'c1','m1','c2','m2'}
    for m,t in totals.items():
        assert all(t[k]==r['counts'][m][k] for k in ('by_task','success','macro'))
    net=[totals[f'm{i}']['success']-totals[f'c{i}']['success'] for i in (1,2)]
    assert r['trials_per_arm']==204800
    assert net==[p['net'] for p in r['pairs']]==[p['wins']-p['losses'] for p in r['pairs']]
    assert sum(net)==r['net']==sum(r['by_bank'])==sum(r['by_task'])
    for k in ('by_task','by_bank'):
        assert r[k]==[sum(x) for x in zip(*(p[k] for p in r['pairs']),strict=True)]
    avg=r['contrasts']['pooled']['macro']
    assert abs(avg['pp']-sum(net)/2048.)<1.e-10
    assert r['passed'] is decide(net,avg['interval'][0])
