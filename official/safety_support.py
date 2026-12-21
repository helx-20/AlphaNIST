"""Which initial slots supplied the safety failures reaching the learner?"""
import numpy as np
from state_risk import load
from matched import sha


def group(mask,starts,counts,rows,loss,baseline=None):
    """Use each original reset once per cause. The two ranks have disjoint catalogs."""
    n=len(mask)
    assert mask.dtype==bool and starts.shape==(n,) and counts.shape==(3,n,8)
    selected=rows[(rows[:,3]==1)&mask[rows[:,2].astype(int)]]
    by_slot=counts[:,:,3].sum(0)
    assert np.array_equal(np.bincount(selected[:,2].astype(int),minlength=n),by_slot*mask)
    admitted=selected if loss else selected[selected[:,6]>0]
    w=admitted[:,5].astype(np.float32).astype(np.float64) if loss else admitted[:,6]
    totals=counts[:,mask].sum((0,1))
    present=np.bincount(admitted[:,2].astype(int),minlength=n)>0
    out=dict(available=int(mask.sum()),draws=int(starts[mask].sum()),steps=int(totals[0]),
             completed=int(totals[1]),raw=len(selected),raw_roots=len(np.unique(selected[:,1])),
             raw_slots=int(((by_slot>0)&mask).sum()),raw_on_branches=int(counts[0,mask,3].sum()),
             raw_on_survivors=int(counts[2,mask,3].sum()),used=len(admitted),
             used_roots=len(np.unique(admitted[:,1])),used_slots=int(present.sum()),
             collection_mass=float(selected[:,4].sum()),coefficient_mass=float(w.sum()))
    if baseline is not None:
        draws,values=baseline
        assert values.shape==counts.shape and not values[[0,2]].any()
        base=values[1,:,3]
        out.update(ordinary_draws=int(draws[mask].sum()),ordinary_steps=int(values[1,mask,0].sum()),
                   ordinary_used=int(base[mask].sum()),ordinary_slots=int(((base>0)&mask).sum()),
                   new_slots=int((present&(base==0)).sum()),
                   missing_slots=int((mask&~present&(base>0)).sum()))
        assert out['new_slots']-out['missing_slots']==out['used_slots']-out['ordinary_slots']
    return out


def by_lineage(rows,ratio,loss):
    """Raw counts and per-pass concentration. A failed root belongs to exactly one group."""
    s=rows[rows[:,3]==1]
    b=s[:,4]/ratio[s[:,2].astype(int)]
    assert np.isin(b,(1/16,1/8,1/4,1/2,1,2)).all()
    labels=(b>=1).astype(int)+(b==2)
    order=s[:,1].argsort()
    assert ((np.diff(s[order,1])!=0)|(np.diff(labels[order])==0)).all()
    entries={}
    for j,name in enumerate(('split','untouched','retained')):
        a=s[labels==j]
        c=a[:,5].astype(np.float32).astype(np.float64) if loss else a[:,6]
        rid=np.unique(a[:,1],return_inverse=True)[1]
        r=np.bincount(rid,weights=c)
        entries[name]=dict(raw=len(a),used=int((c>0).sum()),used_roots=int((r>0).sum()),
                           mass=float(c.sum()),leaf_sq=float(c@c),root_sq=float(r@r))
    return entries


def partition(support,task,mass,starts,counts,rows,loss,ref):
    """Split the high and other sets by task. Each reset belongs to just one cell."""
    assert support.shape==task.shape==mass.shape and support.dtype==bool
    assert np.isin(task,range(5)).all() and np.isfinite(mass).all() and (mass>=0).all()
    def collect(mask):
        r=group(mask,starts,counts,rows,loss,ref)
        r['weighted_steps']=float(mass[mask].sum())
        return r
    rec={}
    for name,mask in [('high',support),('other',~support)]:
        rec[name]=collect(mask)
        for i in range(5):
            rec[name,i]=collect(mask&(task==i))
        for key,value in rec[name].items():
            v=sum(rec[name,i][key] for i in range(5))
            if isinstance(value,float):
                np.testing.assert_allclose(v,value,rtol=1e-12)
            else:
                assert v==value
    return rec


def audit(root,folder,seeds,ticks,ledger,step_mass):
    """Apply the actual safety proposal to both arms, never the binary probe's ranking."""
    coverage=ledger['coverage']
    per_rank=[]
    coefficients=[]
    for rank,seed in enumerate(seeds):
        a=load(folder/f'tree-{seed}.pt')
        path=root/f'proposal-{seed}.pt'
        assert sha(path)==a['proposal']['sha']==ledger['ranks'][rank]['proposal']['sha']
        support=load(path)['high'].numpy()>0
        location=folder/f'coverage-tree-{seed}.pt'
        assert sha(location)==coverage['digests'][rank]
        log=load(location)
        assert log['ticks']==a['ticks']==ticks and log['loss']==(coverage['reduction']=='loss')
        ratio=(a['p']/a['q']).float().double().numpy()
        coefficients.append(by_lineage(log['rows'].numpy(),ratio,log['loss']))
        ref=None
        if ticks<=32000:
            base=load(root/f'control-{seed}.pt')
            assert base['bank']==a['bank'] and base['ticks']==ticks
            ref=(base['draws'].numpy(),base['slots']['counts'].numpy())
        rec=partition(support,a['slots']['cells'].numpy()%5,np.asarray(step_mass[rank]),
                      a['draws'].numpy(),a['slots']['counts'].numpy(),log['rows'].numpy(),log['loss'],ref)
        assert rec['high']['draws']==ledger['ranks'][rank]['high_draws']
        per_rank.append(rec)
    def add(name):
        return {k:sum(r[name][k] for r in per_rank) for k in per_rank[0][name]}
    out={k:add(k) for k in ('high','other')}
    both={k:out['high'][k]+out['other'][k] for k in out['high']}
    assert both['draws']==ledger['draw']['total']==both['completed']+8192
    assert both['steps']==coverage['steps']==ticks*8192
    assert both['available']==16384
    for postfix in ('','_roots','_slots'):
        assert both['raw'+postfix]==coverage['safety']['raw'+postfix]
        key='actual'+(postfix or '_unique')
        assert both['used'+postfix]==coverage['safety'][key]
    c=coverage['coefficients']['per_epoch']['safety']
    actual=c[coverage['reduction']]
    np.testing.assert_allclose(both['coefficient_mass'],actual['mass'],rtol=1e-12)
    np.testing.assert_allclose(both['collection_mass'],coverage['safety']['weighted_mass'],rtol=1e-12)
    if ticks<=32000:
        assert both['ordinary_used']==c['ordinary']['events']
        assert both['ordinary_slots']==c['ordinary']['slots']
        assert both['new_slots']==actual['support']['added']
        assert both['missing_slots']==actual['support']['lost']
    lineage={g:{k:sum(r[g][k] for r in coefficients) for k in coefficients[0][g]} for g in coefficients[0]}
    assert lineage['split']['raw']==both['raw_on_branches']
    assert lineage['retained']['raw']==both['raw_on_survivors']
    for key in ('mass','leaf_sq','root_sq'):
        np.testing.assert_allclose(sum(g[key] for g in lineage.values()),actual[key],rtol=1e-12)
    assert sum(g['used'] for g in lineage.values())==actual['events']
    assert sum(g['used_roots'] for g in lineage.values())==actual['roots']
    tasks=[{k:add((k,i)) for k in ('high','other')} for i in range(5)]
    for item,ref in zip(tasks,ledger['by_task'],strict=True):
        assert sum(g['raw'] for g in item.values())==ref['safety']
    return out,lineage,tasks
