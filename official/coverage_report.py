"""Reconcile actual PPO coverage with the other reduction on identical rollouts."""
import numpy as np
from matched import sha
from admitted_mass import ordinary,profile
from state_risk import load
from risk_coverage import FIELDS
from tree_split import WEIGHTS


def summarize(rows,use,draw,loss):
    ids=use&(draw>0)
    actual=use if loss else ids
    hits=int(ids.sum())
    n=int(use.sum())
    count=int(draw[use].sum())
    def roots(sel):
        return int(len(np.unique(rows[sel,1])))
    def slots(sel):
        return int(len(np.unique(rows[sel,2])))
    return dict(raw=n,raw_roots=roots(use),raw_slots=slots(use),
                weighted_mass=float(rows[use,4].sum()),normalized_mass=float(rows[use,5].sum()),
                draw_hits=hits,draw_roots=roots(ids),draw_slots=slots(ids),
                draw_total=count,draw_duplicates=count-hits,draw_absent=n-hits,
                actual_unique=int(actual.sum()),actual_roots=roots(actual),actual_slots=slots(actual),
                actual_appearances=5*(n if loss else count))


def check(folder,mode,seeds,ticks,loss,ledger,training=None,*,control=None):
    assert mode in ('tree','guided') and (not loss or mode=='tree')
    workers=[]
    ages=[]
    tasks=[]
    all_steps=[]
    lineage=[]
    digests=[]
    for rank,seed in enumerate(seeds):
        path=folder/f'coverage-{mode}-{seed}.pt'
        a=load(path)
        digests.append(sha(path))
        assert a['fields']==list(FIELDS) and a['loss']==loss and a['n']==4096 and a['ticks']==ticks
        n=a['n']
        rows=a['rows'].numpy().copy()
        assert len(rows)>0 and rows.shape[1]==len(FIELDS) and np.isfinite(rows).all()
        j,root,slot,safe,w,normalized,m=rows.T
        assert (rows[:,[0,1,2,3,6]]%1==0).all() and (np.diff(j)>0).all()
        assert ((root>=0)&(j<n*ticks)&(j//n>=root//n)&(j//n-root//n<350)).all()
        assert np.isin(safe,[0,1]).all() and ((j//n-root//n==349)|(safe==1)).all()
        assert ((0<=slot)&(slot<8192)&(w>0)&(normalized>0)&(m>=0)).all()
        # A systematic draw selects floor or ceil of each normalized weight.
        assert (np.abs(m-normalized)<1+1e-10).all()
        order=root.argsort()
        assert ((np.diff(root[order])!=0)|(np.diff(slot[order])==0)).all()
        d=load(folder/f'{mode}-{seed}.pt')
        raw=d['slots']['counts'].numpy()
        tasks.append(d['slots']['cells'].numpy()[slot.astype(int)]%5)
        b=w
        if d.get('proposal') is not None:
            assert mode=='tree' and d['proposal']['period']==8 and d['proposal']['mix']==1/9
            b=w/(d['p']/d['q']).float().numpy()[slot.astype(int)]
        lineage.append(b)
        group=(b>=1).astype(int)+(b==2) if mode=='tree' else np.ones(len(j),dtype=int)
        key=group*8192+slot.astype(int)
        for k,sel in ((2,np.ones(len(slot),dtype=bool)),(3,safe==1)):
            assert np.array_equal(np.bincount(key[sel],minlength=3*8192),raw[:,:,k].flatten())
        if mode=='tree':
            assert np.isin(b,WEIGHTS).all()
            assert np.all(np.bincount(np.unique(root,return_inverse=True)[1],weights=b)<=2)
        else:
            assert np.array_equal(w,(d['p']/d['q']).float().numpy()[slot.astype(int)])
            assert len(np.unique(root))==len(root)
        ages.append((j//n-root//n+1).astype(np.int64))
        rows[:,1]+=rank*(ticks+1)*n
        rows[:,2]+=rank*8192
        counts=a['step_draws'].numpy()
        assert counts.shape==(ticks//32,3)
        assert (counts[:,1]==32*n).all() and ((counts[:,0]>=counts[:,2])&(counts[:,2]>=0)).all()
        all_steps.append(counts.sum(0))
        workers.append(rows)
    rows=np.concatenate(workers)
    task=np.concatenate(tasks)
    steps=np.sum(all_steps,axis=0)
    mask=rows[:,3]==1
    all_events=rows[:,0]>=0
    draw=rows[:,-1].astype(np.int64)
    def tally(sel):
        return summarize(rows,sel,draw,loss)
    out=dict(reduction='loss' if loss else 'draw',digests=digests,
             steps=int(steps[1]),distinct_draw_steps=int(steps[0]),draw_steps_seen_more_than_once=int(steps[2]),
             actual_distinct_steps=int(steps[1] if loss else steps[0]),
             any=tally(all_events),safety=tally(mask),timeout=tally(~mask))
    out['by_task']=[tally(task==i) for i in range(5)]
    out['nongear']=tally(task!=0)
    for key in ('raw','raw_roots','raw_slots','actual_unique','actual_roots','actual_slots','actual_appearances'):
        assert sum(a[key] for a in out['by_task'])==out['any'][key]
    if mode=='tree':
        # The bins refer to branch multipliers. Mass fields always include p/q.
        b=np.concatenate(lineage)
        out['by_weight']={str(w):tally(b==w) for w in WEIGHTS}
    for name in ('any','safety','timeout'):
        r=out[name]
        target=ledger['failure_weights'][name]
        assert r['raw']==target['events'] and r['raw_roots']==target['roots'] and r['raw_slots']==target['slots']
        np.testing.assert_allclose(r['weighted_mass'],target['mass'],rtol=1e-10)
    reference=ordinary(control,seeds,ticks) if control is not None else None
    coef=profile(rows,np.concatenate(ages),loss,reference)
    out['coefficients']=coef
    for key in ('any','safety','timeout'):
        v=coef['per_epoch'][key]
        r=out[key]
        for level,column in [('events','unique'),('roots','roots'),('slots','slots')]:
            assert v[coef['actual']][level]==r['actual_'+column]
            assert v['draw'][level]==r['draw_hits' if level=='events' else 'draw_'+column]
        assert v['draw']['mass']==r['draw_total']
        np.testing.assert_allclose(v['loss']['mass'],r['normalized_mass'],rtol=6e-8)
    if 'all' in ledger:
        assert coef['per_epoch']['early']['loss']['events']==ledger['all']['failed_in_five']
    if training is not None:
        result=out['any']
        for actual,recorded in zip(out['by_task'],training['tasks'],strict=True):
            assert recorded['failed_terminal_appearances']==actual['actual_appearances']
            assert recorded['failed']==actual['raw']
        d=training['draw_summary']
        assert training['all']['failed_terminal_appearances']==result['actual_appearances']
        assert training['all']['steps']==out['steps']
        assert d['unique_terminals']==result['actual_unique']
        assert d['absent_terminals']==result['raw']-result['actual_unique']
        np.testing.assert_allclose(d['conditional_expected_one_epoch'],
                                   result['raw'] if loss else result['normalized_mass'],rtol=1e-10)
    return out
