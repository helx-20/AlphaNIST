"""Estimate conditional risk after an observed failure vs a task-matched success."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from repeat_panel import panel


def analyze(source,rerun,model,bank):
    a,b=[json.loads(p.read_text()) for p in (source,rerun)]
    sha=hashlib.sha256(model.read_bytes()).hexdigest()
    digest=hashlib.sha256(bank.read_bytes()).hexdigest()
    assert a['bank']==b['bank']==digest and a['info']==b['info']
    assert b['horizon_steps']==375 and len(b['trials'])==30
    rows=panel(source,digest,sha)
    assert b['panel']==rows
    task,source_batch,source_lane,slot,tag,group=np.array(rows).T
    orig=np.array([a['trials'][j]['start_xy_z_tilt'][i] for j,i in zip(source_batch,source_lane)])
    bad=np.zeros(len(rows),int)
    total=bad.copy()
    steps=bad.copy()
    delta=np.zeros(3)
    seen=set()
    for j,r in enumerate(b['trials']):
        assert r['seed']==352000+j and r['sha']==sha and r['factor']==.9
        assert r['flags']==['abnormal','assembly_contact_force','oob','success','time_out']
        seen.add(r['initial'])
        ix=np.array(r['lane'])
        assert len(set(ix))==len(ix)==1280-r['excluded'] and ix.min()>=0 and ix.max()<1280
        assert np.array_equal(slot[ix],r['slots']) and np.array_equal(tag[ix],r['tag'])
        assert r['task']==[a['trials'][source_batch[i]]['task'][source_lane[i]] for i in ix]
        delta=np.maximum(delta,np.max(abs(orig[ix]-r['start_xy_z_tilt']),axis=0))
        y=np.array(r['outcome'],bool)
        bad[ix]+=y[:,:3].any(1)|~y[:,3]
        total[ix]+=1
        steps[ix]+=r['length']
    assert (total>0).all() and (total<=30).all()
    rng=np.random.default_rng(52000)
    def counts(mask):
        f,n,s=map(lambda v:int(v[mask].sum()),(bad,total,steps))
        _,ix=np.unique(slot[mask],return_inverse=True)
        rates=np.bincount(ix,weights=bad[mask])/np.bincount(ix,weights=total[mask])
        return dict(equal_slot_rate=float(rates.mean()),slots_with_failure=int((rates>0).sum()),
                    records=int(mask.sum()),slots=len(set(slot[mask])),failed=f,valid=n,
                    excluded=int(mask.sum())*30-n,rate=f/n,steps=s,per10k=10000*f/s)
    def summarize(mask,draws):
        out={name:counts(mask&(group==g)) for g,name in enumerate(['success','failure'])}
        out['difference_pp']=100*(out['failure']['rate']-out['success']['rate'])
        out['interval_pp']=np.percentile(100*(draws[:,1]-draws[:,0]),[2.5,97.5]).tolist()
        return out
    out={}
    pooled=np.zeros((5000,2,2))
    for t,name in enumerate(a['info']['tasks']):
        mask=(task==t)&(group>=0)
        ids,ix=np.unique(slot[mask],return_inverse=True)
        x=np.zeros((len(ids),2,3))
        np.add.at(x,(ix,group[mask]),np.stack([bad[mask],total[mask],np.ones(len(ix))],axis=1))
        # Resample a slot jointly across both source groups, including overlaps.
        sums=np.concatenate([x[rng.integers(len(ids),size=(100,len(ids)))].sum(1) for _ in range(50)])
        draws=sums[:,:,0]/sums[:,:,1]
        out[name]=summarize(mask,draws)
        # Standardize to the original source record counts per task and group,
        # then pool valid trials. Exclusions affect each group's denominator.
        assert (sums[:,:,2]>0).all()
        pooled+=sums[:,:,:2]/sums[:,:,2:]*x[:,:,2].sum(axis=0)[None,:,None]
    pooled=pooled[:,:,0]/pooled[:,:,1]
    fail=group==1
    multiple=fail&(np.bincount(slot[fail],minlength=slot.max()+1)[slot]>1)
    assert fail.sum()==(group==0).sum()==276 and multiple.sum()==75
    # Secondary check using the original failure mix over task and start type.
    cells=task*7+tag
    standard=0.
    for cell in np.unique(cells[fail]):
        ref=(cells==cell)&(group==0)
        assert ref.any()
        standard+=np.mean(cells[fail]==cell)*bad[ref].sum()/total[ref].sum()
    shared=np.isin(slot,np.intersect1d(slot[fail],slot[group==0]))
    return dict(success_standardized_to_failure_mix=float(standard),
                failure_only_slots=counts(fail&~shared),success_only_slots=counts((group==0)&~shared),
                model=sha,bank=digest,unique_batch_obs_hashes=len(seen),max_start_delta=delta.tolist(),
                shared_slots=len(set(slot[fail])&set(slot[group==0])),tasks=out,
                pooled=summarize(group>=0,pooled),single_failure=counts(fail&~multiple),
                repeated_failure=counts(multiple),all_excluded=int((30-total).sum()))

if __name__=='__main__':
    print(json.dumps(analyze(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
