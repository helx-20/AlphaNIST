"""Four-point paired changes and their interaction under two restart rules."""
import json,sys
from pathlib import Path
import numpy as np
import lead_panel
import midway_panel
import hundred_phase as f
from probe_stats import intervals

SEED=972482
AGES=(85,86,87,88)
CODES=('MR','T24','E','Z','MR1')
MIXED=(0,0,1,0,1)
SAME=(2,4)
KEYS=('T24_MR','Z_E','interaction')
SHIFTS=np.array([[-1,1,0,0],[0,0,-1,1],[1,-1,-1,1]])


def load_pair(root,age):
    assert age in AGES
    slots=[None]*5
    anchors=[None]*5
    models={}
    refs=[]
    all_rows={}
    for idx,(src,stem,codes) in enumerate(((lead_panel,'leadPoint',('MR','T24')),
                                           (midway_panel,'midwayBoth',('E','Z','MR')))):
        name=stem+str(age)+'.json'
        panel=src.report(name)
        assert panel['trials']==102400 and panel['at']==age*1000 and panel['slots']==37530
        assert tuple(panel['tasks'])==tuple(f.TASKS) and len(panel['records'])==5
        refs.append([name,f.digest(Path(name))])
        for m in codes:
            n='MR1' if idx and m=='MR' else m
            key=src.at(age,m)[0]
            models[n]=panel['training'][key]['sha']
            items=[]
            for i,(r,s) in enumerate(zip(panel['records'],f.SEEDS,strict=True)):
                assert r['seed']==s and r['models'][key]['sha']==models[n]
                assert r['logs'][key]['gpu']==(1 if idx else MIXED[i])
                if anchors[i] is None:
                    anchors[i]=r['initial']
                assert anchors[i]==r['initial']
                label=midway_panel.early.evaluation(age,m,s) if idx else key
                if idx:
                    assert r['files'][key]==label
                x,slots[i]=f.single(root,dict(r,models={label:r['models'][key]}),label,slots[i])
                assert x.shape==(5,4096) and x.min()>=0 and x.max()<8
                if n=='MR1' and i in SAME:
                    prior=reference[i]
                    assert (label,r['models'][key]['record'])==prior
                items.append(x)
            if n=='MR':
                reference=[(key,r['models'][key]['record']) for r in panel['records']]
            v=np.stack(items)
            np.testing.assert_array_equal(f.counts(v)[0],panel['totals'][key]['by_task'])
            all_rows[n]=v
    assert models['MR']==models['MR1'] and tuple(all_rows)==CODES
    keys=np.stack(slots)
    f.check_slots(keys)
    return keys,np.stack(list(all_rows.values()),axis=-1),dict(panels=refs,models=models)


def encode(y):
    assert y.ndim==5 and y.shape[0]==4 and y.shape[1:3]==(5,5) and y.shape[-1]==5
    assert y.dtype.kind in 'iu' and y.min()>=0 and y.max()<=7
    np.testing.assert_array_equal(y[:,SAME,...,0],y[:,SAME,...,4])
    success=(y[...,:4]==0).mean(0)
    safe=-((y[...,:4]>=1)&(y[...,:4]<=5)).mean(0)
    return np.concatenate((success@SHIFTS.T,safe@SHIFTS.T),axis=-1)


def strata(x,slots,reps,seed):
    assert x.shape==(*slots.shape,6) and slots.dtype.kind in 'iu' and slots.min()>=0
    assert reps>=100 and reps%100==0
    rng=np.random.default_rng(seed)
    means=np.zeros((5,reps,6))
    for i,bank in enumerate(slots):
        for t,row in enumerate(bank):
            _,inv=np.unique(row,return_inverse=True)
            cnt=np.bincount(inv)
            stats=np.stack([np.bincount(inv,weights=v) for v in x[i,t].T],axis=-1)
            for j in range(0,reps,100):
                pick=rng.integers(0,len(cnt),size=(100,len(cnt)))
                c=np.stack([np.bincount(v,minlength=len(cnt)) for v in pick]).astype(float)
                means[i,j:j+100]+=(c@stats)/(c@cnt)[:,None]/5.
    return means


def stats(y,slots,reps=5000):
    x=encode(y)
    by_bank=strata(x,slots,reps,SEED)
    estimates={}
    resamples={}
    counts={}
    for tag,subset in [('five',list(range(5))),('same',list(SAME))]:
        cells=y[:,subset,:,:,:4]
        c=np.stack([(cells==k).sum((0,1,3)).T for k in range(8)],axis=1)
        np.testing.assert_array_equal(c.sum(1),np.full((4,5),4*len(subset)*y.shape[3]))
        change=np.einsum('pm,mot->pot',SHIFTS,c)
        change[:,1:]*=-1
        np.testing.assert_array_equal(change[:,0],change[:,1:].sum(1))
        counts[tag]=dict(counts=c.tolist(),success_and_removed=change.tolist())
        v=x[subset].mean((0,1,2))*100
        z=by_bank[subset].mean(0)*100
        totals=change.sum(-1)
        expected=np.r_[totals[:,0],totals[:,1:6].sum(1)]*(100/c[0].sum())
        np.testing.assert_allclose(v,expected,atol=1e-10)
        names=[tag+'_'+m+'_'+p for m in ('success','contact') for p in KEYS]
        for name,a,b in zip(names,v,z.T,strict=True):
            estimates[name]=float(a)
            resamples[name]=b
    check=np.zeros((4,5,8,8),dtype=int)
    for i,point in enumerate(y):
        for j,bank in enumerate(point):
            np.add.at(check[i,j],(bank[...,0],bank[...,4]),1)
    assert np.array_equal(check.sum((2,3)),np.full((4,5),5*y.shape[3]))
    out=intervals(estimates,resamples,list(estimates))
    assert out['family']==12
    return dict(**out,seed=SEED,draws=reps,breakdown=counts,mr=check.tolist())


def run(root):
    records=[load_pair(root,a) for a in AGES]
    keys=records[0][0]
    for x in records[1:]:
        np.testing.assert_array_equal(keys,x[0])
    y=np.stack([x[1] for x in records])
    return dict(**stats(y,keys),ages=AGES,methods=CODES,outcomes=f.NAMES,tasks=f.TASKS,
                labels=KEYS,inputs=[x[2] for x in records],shared=SAME)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False))
