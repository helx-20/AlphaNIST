"""Conditional reset noise with independent jitter in equal-probability strata."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from advantage_check import sha_file
from online_starts import CAP, SPAN
from search_trial import Trial
from slot_advantage import episode_sums
from state_risk import digest, load

COLUMNS = ('rj45_count', 'high_priority', 'failure', 'weighted_failure', 'weighted_unsafe',
           'weighted_timeout', 'weighted_length', 'weighted_rj_length', 'weighted_energy',
           'weighted_signed', 'weighted_mass')
ORDERS = ('task', 'priority', 'type_priority')


def task_variance(n):
    """Per-task count variance, including for an interval wholly inside one stratum."""
    n = np.asarray(n, dtype=int)
    assert n.ndim==1 and np.all(n>=0)
    a = n[:,None]*np.arange(5)
    b = a+n[:,None]
    left = np.minimum(b, 5*(a//5+1))-a
    right = np.where(b//5 > a//5, b%5, 0)
    return (left*(5-left)+right*(5-right))/25.


def position(slot, u, cells, q, cdf, order):
    """Reorder whole CDF intervals, preserving the draw position within each slot."""
    slots = np.argsort(cells%5, kind='stable')
    index = np.searchsorted(cdf, u, side='right')
    assert np.array_equal(slot, slots[index])
    np.testing.assert_allclose(np.diff(np.r_[0., cdf]), q[slots], atol=1.e-12, rtol=0)
    fraction = (u-np.r_[0.,cdf[:-1]][index])/(np.diff(np.r_[0.,cdf])[index])
    assert (fraction>=0).all() and (fraction<1).all()
    assert np.array_equal(np.sort(order), np.arange(len(slots)))
    low = np.empty_like(q)
    low[order] = np.r_[0.,q[order].cumsum()[:-1]]
    z = low[slot]+fraction*q[slot]
    assert z.min()>=0 and z.max()<=1+1.e-12
    return np.minimum(np.nextafter(1.,0.), z)


def reduction(sample, x, n, halves):
    """Cross-product of centered bin means on two disjoint halves of an observed window.

    For a batch of size b the variance removed by independent draws in b strata
    is b times the variance of the b conditional means. Estimate that variance by
    cross multiplication to avoid squaring noisy means in sparsely populated bins.
    No adjustment for policy drift or temporal dependence is implied.
    """
    assert x.ndim==2 and x.shape[0]==len(sample)==len(halves)==n.sum()
    assert np.all((sample>=0)&(sample<1)) and np.isfinite(x).all()
    assert halves.dtype==np.bool_ and n.dtype.kind in 'iu' and n.min()>=0
    sizes, counts = np.unique(n[n>0], return_counts=True)
    boundaries = [np.arange(1,k,dtype=float)/k for k in sizes]
    edges = np.concatenate(boundaries)
    sides = []
    for which in (halves, ~halves):
        sel = np.flatnonzero(which)
        ids = sel[np.argsort(sample[sel])]
        lookup = np.searchsorted(sample[ids],edges,side='left')
        csum = np.vstack((np.zeros(x.shape[1]),x[ids].cumsum(0)))
        parts = []
        start = 0
        for k in sizes:
            stop = start+k-1
            at = np.concatenate(([0],lookup[start:stop],[len(ids)]))
            weight = np.diff(at)
            assert weight.min()>0
            means = np.diff(csum[at],axis=0)/weight[:,None]
            parts.append(means-means.mean(0))
            start = stop
        sides.append(parts)
    return sum(t*(a*b).sum(0) for a,b,t in zip(*sides,counts,strict=True))


def signed(data, rows, block=64):
    """Sum of signed standardized advantages on every original trajectory."""
    updates, columns, steps, lanes = data.shape
    assert columns==3 and steps==32
    ticks = updates*steps
    end, lane, _, length = rows[:,:4].T
    result = np.zeros(len(rows))
    for i in range(0,lanes,block):
        size = min(block,lanes-i)
        ix = np.flatnonzero((lane>=i)&(lane<i+size)&(length>0))
        take = ix[np.argsort(lane[ix],kind='stable')]
        first = (lane[take].astype(np.int64)-i)*ticks+end[take]-length[take]
        assert first[0]==0 and np.array_equal(first+length[take],np.r_[first[1:],ticks*size])
        a = data[:,1,:,i:i+size].numpy().transpose(2,0,1)
        result[take] = np.add.reduceat(a.ravel(),first,dtype=np.float64)
    return result


def inspect(cells, z, energy, signs, ticks, seed):
    assert len(cells)==8192 and np.array_equal(np.unique(cells),np.arange(35))
    rows = z['rows'].numpy()
    end, _, slot, length, result, bits, ticket = rows.T
    start = end-length
    assert np.array_equal(np.sort(ticket),np.arange(len(ticket)))
    draws = z['uniforms'].numpy()
    keep = (start>0)&(start<=ticks-CAP)
    assert np.all(result[keep]>0)
    laws = z['laws'].numpy()
    cuts = z['boundaries']
    assert cuts==[0,*range(SPAN+CAP,ticks+2,SPAN)]
    task = cells%5
    totals = np.bincount(start,minlength=ticks+1)
    assert totals[0]==4096 and len(totals)==ticks+1
    all_n = totals[1:-1]
    assert np.array_equal(laws.shape,[len(cuts),len(cells)])
    stats = dict(draws=int(all_n.sum()), ticks=len(all_n), median=float(np.median(all_n)),
                 independent=all_n.sum()*.16, stratified=task_variance(all_n).sum(0).tolist())
    stats['independent'] = float(stats['independent'])
    output = []
    rng = np.random.default_rng(137803+seed)
    for j, tick in enumerate(cuts):
        if j==0 or tick>ticks-CAP:
            continue
        finish = min(cuts[j+1] if j+1<len(cuts) else ticks+1, ticks-CAP+1)
        n = totals[tick:finish]
        ids = np.flatnonzero((start>=tick)&(start<finish))
        assert keep[ids].all() and len(ids)==n.sum() and n.max()>0
        q = laws[j]
        assert np.all(q>0)
        np.testing.assert_allclose(np.bincount(task,q),np.full(5,.2),atol=1.e-12,rtol=0)
        ix = slot[ids]
        w = bits[ids].view(np.float32).astype(float)
        np.testing.assert_array_equal((laws[0,ix]/q[ix]).astype(np.float32),w)
        priority = q/laws[0]
        kind = cells//5
        s = np.arange(len(q))
        order = np.lexsort((s,priority,task))
        high = np.zeros_like(task,dtype=bool)
        for t in range(5):
            group = order[task[order]==t]
            high[group[-((len(group)+9)//10):]] = True
        rj = task[ix]==4
        fail = result[ids]>1
        x = np.column_stack((rj, high[ix], fail, w*fail, w*(result[ids]==3),
                             w*(result[ids]==2), w*length[ids], w*length[ids]*rj,
                             w*energy[ids], w*signs[ids], w))
        assert x.shape[1]==len(COLUMNS)
        variances = x.var(0)*len(ids)
        split = rng.permutation(len(ids))%2==0
        positions = {'task':(task[ix]+rng.random(len(ids)))/5.}
        for key, seq in [('priority',order), ('type_priority',np.lexsort((s,priority,kind,task)))]:
            positions[key]=position(ix,draws[ticket[ids]],cells,q,z['cdf'][j].numpy(),seq)
        removed = {key:reduction(a,x,n,split).tolist() for key,a in positions.items()}
        output.append(dict(first=tick,last=finish-1,starts=len(ids),actions=int(length[ids].sum()),
                           variance=variances.tolist(),removed=removed))
    return dict(assignment=stats, windows=output)

def combine(items):
    stats = [item['assignment'] for item in items]
    windows = [r for item in items for r in item['windows']]
    trials = sum(q['ticks'] for q in stats)
    base = np.sum([r['variance'] for r in windows],axis=0)
    assert np.all(base>0) and trials>0
    orders = {}
    for k in ORDERS:
        saved = np.sum([r['removed'][k] for r in windows], axis=0)/base
        orders[k] = dict(zip(COLUMNS,saved.tolist(),strict=True))
    return dict(reset_ticks=trials,draws=sum(q['draws'] for q in stats),
                independent_sd=float(np.sqrt(sum(v['independent'] for v in stats)/trials)),
                stratified_sd=np.sqrt(np.sum([v['stratified'] for v in stats],axis=0)/trials).tolist(),
                observed_starts=sum(r['starts'] for r in windows),
                observed_actions=sum(r['actions'] for r in windows),
                removed_fraction=orders)


def run(target, seed):
    trial = Trial('history', seed, 1000)
    folder = trial.folder(target)
    proof = Path(trial.stem+'.json')
    evidence = Path(f'advantageHistory{seed}U1000.json')
    record, trace = [json.loads(x.read_text()) for x in (proof,evidence)]
    assert record['stem']==trace['name']==trial.stem and record['solver_faults']==0
    assert trace['proof']==digest(proof) and trace['model']==record['model']['sha']
    items = []
    for rank, t, m in zip(trial.seeds,record['ranks'],trace['sources'],strict=True):
        path = folder/f'control-{rank}.pt'
        p = folder/f'advantages-{rank}.pt'
        assert digest(path)==t['record'] and sha_file(p)==m['trace']
        data, raw = load(path), load(p)
        assert rank==t['seed']==m['seed']==data['seed']==raw['seed']
        assert raw['name']==trial.stem and raw['data'].shape==(1000,3,32,4096)
        s = data['draw_summary']
        rows = s['rows'].numpy()
        signs = signed(raw['data'],rows)
        energy = episode_sums(raw['data'],rows)[:,1].copy()
        del raw
        assert data['ticks']==32000
        a = inspect(data['slots']['cells'].numpy(),s,energy,signs,data['ticks'],rank)
        a.update(seed=rank,trace=m['trace'],history=t['record'])
        items.append(a)
    return dict(stem=trial.stem,training=trace['proof'],model=trace['model'],
                diagnostics_only=True,columns=COLUMNS,summary=combine(items),workers=items)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
