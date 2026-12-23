"""Verify each refit before accepting the new tables or any trajectory recorded under them."""
from pathlib import Path
import numpy as np
import torch

from pool_catalog import SEEDS,WIDTH,SIZE,location,score_table
from refresh_fit import signature,samples
from search_trial import SAFETY
from state_risk import digest,load
from target_training import fingerprint


def changes(tasks,p,q,at,slot,u,summary,series):
    edges=series['ends']
    tables=summary['versions'].numpy()
    assert np.array_equal(tables[0],q)
    assert summary['after']==edges and tables.shape==(1+len(edges),len(tasks))
    cut=np.searchsorted(at//WIDTH,edges,side='right')
    assert list(cut)==summary['reset_offset']
    assert list(cut)==series['offsets'][series.get('seeds',SEEDS).index(series['seed'])]
    left=0
    by_task=np.zeros(5)
    for j,right in enumerate([*cut,len(at)]):
        r=tables[j]
        if j:
            np.testing.assert_allclose(r,series['q'][j-1],atol=0,rtol=2.e-14)
        assert abs(r.sum()-1)<1.e-10 and r.min()>=.5/len(tasks)
        assert (p/r).max()*4/3<2.8 and right>left
        cdf=r.cumsum()
        cdf[-1]=1.
        picked=np.searchsorted(cdf,u[left:right],side='right')
        assert np.array_equal(picked,slot[left:right])
        count=np.bincount(picked,minlength=len(tasks))
        assert np.array_equal(count,summary['per_version'][j].numpy())
        by_task+=np.bincount(tasks,weights=count*(p/r),minlength=5)
        left=right
    np.testing.assert_allclose(by_task,summary['weighted_draws'],rtol=2.e-10,atol=1.e-10)
    return (p/tables).astype(np.float32)


class Match:
    """Check each fit row against an independently reconstructed completed path."""
    def __init__(self,series,seed):
        self.rows=series['meta'][series.get('seeds',SEEDS).index(seed)]
        self.cohorts=series['cohorts']
        self.cursor=[0]*len(self.cohorts)

    def compare(self,t,done,bad,sf,root,slot,units,task,z):
        if not len(done):
            return
        for j,c in enumerate(self.cohorts):
            if t<c.start or t>=c.at:
                continue
            born=root[done]//WIDTH
            lane=np.sort(done[(born>=c.start)&(born<c.stop)])
            if not len(lane):
                continue
            cls=np.zeros(WIDTH,dtype=np.int64)
            cls[bad]=2-sf.astype(np.int64)
            values=np.stack((t*WIDTH+lane,root[lane],slot[lane],t+1-root[lane]//WIDTH,cls[lane],
                             z[lane].view(np.int32),task[lane],units[lane]),1)
            a=self.cursor[j]
            observed=self.rows[j][a:a+len(lane)][:,[0,1,2,3,5,6,7,8]]
            assert np.array_equal(values,observed),(j,t)
            self.cursor[j]+=len(lane)

    def finish(self):
        assert self.cursor==[len(r) for r in self.rows]


def verify(root,trial,lines,bank,reference,limit=2,*,resume=None):
    from flow_fit import train
    from flow_hook import rescore
    from flow_paths import schedule,validate
    assert 1<=limit<=len(schedule(trial.updates))
    ref=reference['sha']
    folder=trial.folder(root/'target20')
    if resume is None:
        assert limit in (1,2)
        classifier=root/'rollouts'/'StableEqual20.pt'
        assert digest(classifier)==SAFETY
        current=load(classifier)['model']
        initial=load(location(root)/'reference.pt')['scores']
    else:
        from grow_source import PARENTS
        parent=PARENTS[trial.name]
        assert signature(resume['model'])==parent['model']
        assert fingerprint([resume['scores']])==parent['scores']
        current,initial=resume['model'],resume['scores']
    cohorts=schedule(trial.updates)[:limit]
    ends=[c.at for c in cohorts]
    first=signature(current)
    for j in range(2):
        assert lines.count(' '.join(map(str,['FLOW_START',j,first,*[c.at for c in schedule(trial.updates)]])))==1
    meta=[[],[]]
    offsets=[[],[]]
    q=[]
    result=[]
    for c in cohorts:
        path=folder/f'risk-{c.at}.pt'
        recorded=load(path)
        summary=recorded['summary']
        assert summary['previous']==signature(current) and summary['reference']==ref
        assert summary['current']==signature(recorded['model'])
        files=samples(folder,c.at)
        for k,file in enumerate(files):
            assert digest(file)==summary['sources'][k]['sha']
            d=load(file)
            held=validate(d,c)
            m=d['meta'].numpy()
            roots=len(np.unique(m[:,1]))
            assert lines.count(f'FLOW_PATHS {k} {c.at} {len(m)} {roots} {int(held.sum())}')==1
            meta[k].append(m)
            del d
        threads=torch.get_num_threads()
        try:
            torch.set_num_threads(summary['threads'])
            updated=train(current,files,c)
            after=rescore(updated['model'],location(root),ref)
        finally:
            torch.set_num_threads(threads)
        assert updated['summary']=={k:v for k,v in summary.items() if k not in ('reference','scores')}
        assert summary['scores']==fingerprint([after]) and torch.equal(after,recorded['scores'])
        current=updated['model']
        p,r=score_table(bank['cells'],after)
        before=q[-1] if q else score_table(bank['cells'],initial)[1].numpy()
        tv=float(np.abs(before-r.numpy()).sum()*.5)
        for k in range(2):
            prefix=f"FLOW_READY {k} {c.at} {signature(current)} {digest(path)} "
            ready,=[t[len(prefix):] for t in lines if t.startswith(prefix)]
            count,distance=ready.split()
            assert abs(float(distance)-tv)<1.e-10 and int(count)>0
            offsets[k].append(int(count))
        q.append(r.numpy())
        result.append(dict(fit=summary,sha=digest(path),tv=tv,q=np.bincount(bank['cells'].numpy()%5,
                           weights=q[-1],minlength=5).tolist(),ess=float(1/(p*p/r).sum())))
    if limit==len(schedule(trial.updates)) and any(x.startswith('TRAIN_END ') for x in lines):
        for k in range(2):
            assert lines.count(' '.join(map(str,['FLOW_END',k,signature(current),*offsets[k]])))==1
    return dict(seeds=trial.seeds,ends=ends,meta=meta,cohorts=cohorts,offsets=offsets,q=q),result
