"""How many real resets were selected or interrupted in periodic splitting?

An original lane can split or enter one lottery, never both. A spent-low
survivor stays at 4/3 to reset, and no child can be in the lottery.
"""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from state_risk import load,digest
from start_groups import TASKS,TAGS,N,SLOT_FIELDS


def bound(unknown,copies):
    """Tight marginal bounds using same-task capacity, within a worker."""
    assert unknown.shape==copies.shape==(7,5)
    assert np.all(unknown>=0) and np.all(copies>=0)
    d=copies.sum(0)
    tail=unknown.sum(0)-d
    assert (tail>=0).all()
    return np.maximum(0,unknown-tail),np.minimum(unknown,d)


def account(draws,done,first,extra,n):
    """Work at the individual slot before aggregation."""
    assert done.shape==(3,len(draws))
    assert all(x.shape==draws.shape and np.all(x>=0) for x in (*done,first,extra))
    high,plain,low=done
    open_high=first+extra-high
    unknown=draws-first-plain-low
    assert (open_high>=0).all() and (unknown>=0).all()
    assert np.array_equal(open_high+unknown,draws+extra-done.sum(0))
    assert int(draws.sum()-done.sum())==n
    assert int(unknown.sum()+open_high.sum())==int(n+extra.sum())
    return open_high,unknown


def axis(c,x):
    assert c.shape==x.shape and np.all((0<=c)&(c<35))
    out=np.zeros(35,dtype=np.int64)
    np.add.at(out,c,x)
    assert out.sum()==x.sum()
    return out.reshape(7,5)


def worker(base,ref,index):
    meta=ref['ranks'][index]
    name=ref['stem']
    assert Path(name).name==name and name.startswith('Search') and ref['updates']==1000
    folder=base/name
    def checked(path,k):
        assert digest(path)==meta[k]
        return load(path)
    arm=ref['arm']
    r=checked(folder/f"{arm}-{meta['seed']}.pt",'record')
    assert r['seed']==meta['seed'] and r['ticks']==32000 and r['bank']==meta['bank']
    assert r['slots']['fields']==list(SLOT_FIELDS) and r['slots']['tags']==list(TAGS)
    cells=r['slots']['cells'].numpy().astype(np.int64)
    draws=r['draws'].numpy().astype(np.int64)
    assert cells.shape==draws.shape==(8192,)
    assert draws.sum()==meta['draws']
    v=r['slots']['counts'].numpy().astype(np.int64)
    assert v.shape==(3,8192,8) and v[:,:,0].sum()==N*32000 and (v>=0).all()
    out=dict(issued=draws,steps=v[:,:,0].sum(0),terminals=v[:,:,1].sum(0),
             failures=v[:,:,2].sum(0),safety=v[:,:,3].sum(0))
    group=lambda x:axis(cells,x)
    if arm=='control':
        assert not np.any(v[[0,2]])
        tail=draws-out['terminals']
        assert tail.sum()==N and (tail>=0).all()
        return cells,{k:group(x) for k,x in out.items()}
    assert arm=='tree'
    f=checked(folder/f"tree-1000-{index}.pt",'split')
    assert f['ticks']==r['ticks'] and f['rank']==index
    assert torch.equal(f['slot_totals']['counts'],r['slots']['counts'])
    assert f['fields']==['tick','task','age','slot','fan','units_before','score','copy_count']
    raw=f['rows'].numpy()
    assert np.all(raw[:,[0,1,2,3,4,5,7]]%1==0)
    tick,task,age,slot,fan,before,_,copies=raw.astype(np.int64).T
    assert (slot>=0).all() and (slot<len(draws)).all() and np.array_equal(task,cells[slot]%5)
    assert np.isin(before,(6,12)).all() and np.isin(fan,(2,4)).all()
    assert (before>=3*fan).all() and np.all(fan==copies+1)
    assert (age>0).all() and np.all(tick>=age) and (age<350).all()
    tally=lambda x:np.bincount(slot,x,minlength=len(draws)).astype(np.int64)
    first=tally(before==12)
    extra=tally(copies)
    assert int(first.sum())==meta['forks']['events']-meta['forks']['repeated']
    assert int(extra.sum())==meta['forks']['copies']
    open_high,unknown=account(draws,v[:,:,1],first,extra,N)
    assert open_high.sum()==meta['forks']['open_children']
    assert 3*extra.sum()-v[2,:,1].sum()==meta['forks']['open_survivors']
    out.update(split_roots=first,extra=extra,repeat_events=tally(before==6),
               split_through_five=tally((age<=5)&(before==12)),open_children=open_high,
               branch_steps=v[0,:,0],branch_ends=v[0,:,1],branch_failures=v[0,:,2],
               retained_steps=v[2,:,0],retained_ends=v[2,:,1],retained_failures=v[2,:,2])
    z={k:group(x) for k,x in out.items()}
    lost_min,lost_max=bound(group(unknown),z['extra'])
    z.update(cut_min=lost_min,cut_max=lost_max)
    lost=z['extra'].sum(0)
    assert np.all(3*lost>=z['retained_ends'].sum(0))
    assert np.array_equal(lost,[item['copies'] for item in meta['forks']['by_task']])
    return cells,z


def summarize(v):
    def row(a):
        z={k:int(t[a].sum()) for k,t in v.items()}
        z['timeout']=z['failures']-z['safety']
        if 'extra' in z:
            assert 0<=z['cut_min']<=z['cut_max']<=z['issued']-z['split_roots']
        return z
    # Intervals for different tags cannot reach their extremes together.
    whole=row(slice(None))
    if 'extra' in whole:
        assert whole['cut_min']<=whole['extra']<=whole['cut_max']
        whole['cut_min']=whole['cut_max']=whole['extra']
    return dict(all_cells=whole,by_tag=[row(i) for i in range(7)],
                cells=[row((i,j)) for i in range(7) for j in range(5)])


def run(root,source):
    d=json.loads(source.read_text())
    wave=d['plan']['wave']
    assert d['plan']['method'] in ('broad','retainbroad','retainmean','softtime',
                                   'producttime','protect','protectret')
    assert list(d['tasks'])==list(TASKS)
    assert digest(root/f'search45/wave{wave}/choice.json')==d['lock']
    base=root/'transport50/review'/f'flow{wave}'
    all_arms={}
    sums={}
    for i in (1,2):
        pair={}
        for side in ('c','m'):
            key=side+str(i)
            ref=d['training'][key]
            assert ref['solver_faults']==0 and ref['entropy']==0
            ranks=[]
            merged={}
            for j in (0,1):
                c,v=worker(base,ref,j)
                ranks.append(c)
                for k,a in v.items():
                    merged[k]=merged.get(k,0)+a
            if side=='c':
                catalogs=ranks
            else:
                np.testing.assert_array_equal(ranks,catalogs)
            item=summarize(merged)
            for field,t in [('terminals','done'),('failures','failed'),
                            ('steps','steps'),('safety','safety'),('timeout','timeout')]:
                assert item['all_cells'][field]==ref['total'][t]
            pair[side]=merged
            all_arms[key]=item
            for k,row in merged.items():
                a=sums.setdefault(side,{})
                a[k]=a.get(k,0)+row
        assert pair['m']['steps'].sum()==pair['c']['steps'].sum()==262144000
    return dict(source=digest(source),method=d['plan']['method'],diagnostic_only=True,
                tags=list(TAGS),tasks=list(TASKS),order='5 * tag + task',
                arms=all_arms,pooled={k:summarize(v) for k,v in sums.items()})


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),allow_nan=False,indent=2))
