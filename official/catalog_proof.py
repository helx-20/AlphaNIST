"""Replay the chronology of every split, release and proposal using independent CPU reductions."""
import numpy as np
import torch

from pool_catalog import WIDTH,SIZE,SEEDS
from state_risk import digest,load
from target_training import fingerprint


DIVISOR={'histplain':0,'histtree':50,'histlight':200,'flatplain':0}


def schedule(name,n):
    assert n in (36,5000) and name in DIVISOR
    if name=='flatplain':
        return []
    return [512,1024] if n==36 else [32*i for i in range(1,n) if not i%(100 if i<=1000 else 500)]


def same(a,b):
    np.testing.assert_allclose(a,b,rtol=5.e-12,atol=2.e-13)


def advance(x,acc,previous,local,laws):
    """Use sorted ranks to assign ties to the highest band that contains the tied value."""
    size=len(x)
    bins=np.arange(1,32)*size//32
    rank=np.searchsorted(np.sort(x),x,side='right')-1
    group=np.searchsorted(bins,rank,side='right')
    assert group.min()>=0 and group.max()<32
    assert local.shape==(2,2,size) and local.min()>=0 and (local[:,0]>=local[:,1]).all()
    if len(laws)==1:
        assert not local[1].any()
    terms=np.zeros((4,size))
    for i,q in enumerate(laws[::-1][:2]):
        terms[:2]+=local[i]/12.
        terms[2:]+=local[i]/(12.*size*q)
    assert terms[0].sum()>0
    acc*=previous
    acc+=terms
    n,b,c,d=acc
    assert (n>=b).all() and (c>=d).all() and (n>=0).all()
    counts=np.bincount(group,minlength=32)
    raw=np.bincount(group,weights=x,minlength=32)/counts.clip(min=1)
    mass=np.bincount(group,weights=c,minlength=32)
    fail=np.bincount(group,weights=d,minlength=32)
    band=np.divide(fail,mass,out=raw.copy(),where=mass>0)
    mean=(b+8*band[group])/(n+8)
    root=np.sqrt(mean)
    q=.5/size+.5*root/root.sum() if root.sum()>0 else np.ones(size)/size
    return q,dict(slots=counts,prior=raw,corrected=mass,failed=fail,mean=band),terms


def verify(trial,lines,folder,risk,tasks,q0):
    name=trial.name
    ends=schedule(name,trial.updates)
    rows=[]
    stamps=[]
    offsets=[]
    for seed in trial.seeds:
        path=folder/f'history-{seed}.pt'
        log=load(path)
        assert log['seed']==seed and log['after']==ends and len(log['entries'])==len(ends)
        raw=load(folder/f'{trial.arm}-{seed}.pt')
        draw=raw['draw_summary']
        tables=draw['versions']
        assert draw['after']==ends and tables.shape==(1+len(ends),SIZE)
        assert np.array_equal(q0,tables[0].numpy())
        if rows:
            assert torch.equal(tables,previous)
        previous=tables
        offsets.append(draw['reset_offset'])
        stamps.append(digest(path))
        prefix=' '.join(map(str,['HISTORY_START',seed,name,28800,DIVISOR[name],*ends]))
        last=' '.join(map(str,['HISTORY_END',seed,stamps[-1],*offsets[-1]]))
        assert lines.count(prefix)==lines.count(last)==1
        rows.append(log['entries'])
    assert sum(x.startswith('HISTORY_READY ') for x in lines)==len(ends)*2
    laws=[q0]
    acc=np.zeros((4,SIZE))
    last=0
    audit=[]
    p=.2/np.bincount(tasks)[tasks]
    for j,t in enumerate(ends):
        entry=rows[0][j]['update']
        assert entry==rows[1][j]['update'] and entry['tick']==t and entry['last_birth']==t-350
        slots=[r[j]['local'] for r in rows]
        for data in slots:
            assert data.dtype==torch.long and data.shape==(2,2,SIZE) and data.min()>=0
            assert (data[:,1]<=data[:,0]).all()
        decay=2.**(-(t-last)/28800)
        assert entry['decay']==decay
        proposal,groups,add=advance(risk,acc,decay,(slots[0]+slots[1]).numpy(),laws)
        same(entry['totals'],add.sum(1))
        same(entry['history'],acc.sum(1))
        assert entry['seen']==np.count_nonzero(acc[0])
        for key,val in groups.items():
            same(entry['bands'][key],val)
        q=tables[j+1].numpy()
        same(q*SIZE,proposal*SIZE)
        sha=fingerprint([tables[j+1]])
        assert sha==entry['table']
        same(entry['tv'],.5*np.abs(q-laws[-1]).sum())
        same(entry['expected'],1./(p*p/q).sum())
        for k,s in enumerate(trial.seeds):
            prefix=f'HISTORY_READY {s} {t} {offsets[k][j]} {sha} '
            line,=[x for x in lines if x.startswith(prefix)]
            same(float(line[len(prefix):]),entry['tv'])
        laws.append(q)
        last=t
        audit.append(dict(tick=t,seen=entry['seen'],table=sha,tv=entry['tv'],proposal_ess=entry['expected'],
                          slot_mass=entry['totals'],q=np.bincount(tasks,weights=q,minlength=5).tolist()))
    return dict(seeds=trial.seeds,ends=ends,q=laws[1:],offsets=offsets,history=rows,quota=DIVISOR[name]),dict(
        classifier_fixed=True,method=name,denominator=DIVISOR[name],evidence=stamps,updates=audit)


class Check:
    """Rebuild the two integer histograms per cohort strictly from the terminal tape."""
    def __init__(self,series,seed):
        self.edges=np.array(series['ends'],dtype=np.int64)
        self.saved=series['history'][series.get('seeds',SEEDS).index(seed)]
        self.counts=np.zeros((len(self.edges),2,2,SIZE),np.int64)

    def compare(self,t,done,bad,sf,root,slot,units,task,z):
        if not self.saved:
            return
        for cause,index in enumerate((done,bad)):
            if not len(index):
                continue
            birth=root[index]//WIDTH
            group=np.searchsorted(self.edges-350,birth,side='left')
            ok=group<len(self.edges)
            g=group[ok]
            old=(g>0)&(birth[ok]<=self.edges[np.maximum(g-1,0)])
            ix=index[ok]
            np.add.at(self.counts,(g,old.astype(int),cause,slot[ix]),units[ix])

    def finish(self):
        for i,row in enumerate(self.saved):
            assert np.array_equal(row['local'].numpy(),self.counts[i]),i
