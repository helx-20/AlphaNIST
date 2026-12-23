"""Out-of-catalog classifier comparisons on the unsplit mixed-reset training arm."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pool_catalog import SIZE,WIDTH,SEEDS,location
from refresh_fit import signature
from search_trial import Trial,SAFETY
from state_risk import Risk,digest,load,predict


def top(score,p,cut):
    """Fix the threshold by target mass on the entire catalog, never by observed counts."""
    assert len(score)==len(p) and 0<cut<1 and np.isfinite(score).all() and (p>0).all()
    assert abs(p.sum()-1)<1.e-10
    order=np.argsort(-score,kind='stable')
    keep=np.zeros_like(p)
    x=p[order]
    keep[order]=np.clip((cut-np.r_[0.,x.cumsum()[:-1]])/x,0,1)
    assert abs(keep@p-cut)<1.e-10
    return keep


def labels(rec,bill,rank,width=WIDTH):
    """Reconstruct all starts with a complete horizon, including every clean success."""
    assert rec['mode']=='control' and rec['ticks']==bill['ticks'] and bill['n']==width
    resets=rec['draw_summary']['resets'].numpy().astype(np.int64)
    root,slot=resets.T
    rows=bill['rows'].numpy()
    assert np.array_equal(rows[:,0].astype(np.int64)%width,rows[:,1].astype(np.int64)%width)
    assert len(np.unique(root))==len(root)
    keep=(root//width<=rec['ticks']-350)
    assert keep.any()
    # Associate each natural terminal with its very next reset on that lane.
    order=np.lexsort((root//width,root%width))
    sequence=root[order]
    ix=np.flatnonzero(np.diff(sequence%width)==0)
    left,right=sequence[ix],sequence[ix+1]
    assert ((right-left>=width)&(right-left<=width*350)).all()
    assert (rec['ticks']-(sequence[np.r_[np.diff(sequence%width)!=0,True]]//width)<350).all()
    assert not np.isin(root[keep],sequence[np.r_[np.diff(sequence%width)!=0,True]]).any()
    ends=rows[:,0].astype(np.int64)+width
    reverse=np.argsort(right)
    j=reverse[np.searchsorted(right[reverse],ends)]
    assert np.array_equal(right[j],ends) and np.array_equal(left[j],rows[:,1])
    assert np.array_equal(slot[order[ix[j]]],rows[:,2])
    cls=np.zeros(len(root),dtype=np.int8)
    cls[order[ix[j]]]=2-rows[:,3].astype(np.int8)
    clock=(root//width)*2*width+rank*width+root%width
    return clock[keep],slot[keep],cls[keep]


def counts(rows,p,q):
    clock,slot,cls=(np.concatenate(v) for v in zip(*rows,strict=True))
    assert len(np.unique(clock))==len(clock) and np.isin(cls,[0,1,2]).all()
    assert (slot>=0).all() and slot.max()<len(p)
    first=np.lexsort((clock,slot))
    first=first[np.r_[True,np.diff(slot[first])!=0]]
    def histogram(i,weight):
        target=np.bincount(3*slot[i]+cls[i],weights=weight[slot[i]],minlength=3*len(p))
        return target.reshape(-1,3)
    return (histogram(slice(None),p/q),histogram(first,p),
            dict(complete=len(slot),failed=int((cls>0).sum()),first=len(first),
                 first_failed=int((cls[first]>0).sum()),unseen_mass=float(1-p[slot[first]].sum())))


def metrics(hist,score,p):
    mass=hist.sum(1)
    failed=hist[:,1:].sum(1)
    assert hist.shape==(len(p),3) and failed.sum()>0
    out=dict(brier=float(((score**2)@hist[:,0]+(1-score)**2@failed)/mass.sum()),
             predicted=float(score@mass/mass.sum()),observed=float(failed.sum()/mass.sum()),top={})
    for cut in (.01,.10):
        z=top(score,p,cut)
        safety,timeout=z@hist[:,1:]
        row=dict(nonzero=int((z>0).sum()),target=float(z@p),mass_share=float(z@mass/mass.sum()),
                 coverage=float(z@failed/failed.sum()),safety=float(safety),timeout=float(timeout),
                 rate=float(z@failed/(z@mass)) if z@mass else None)
        out['top'][str(cut)]=row
    return out


@torch.no_grad()
def run(root):
    search=root/'target20'/'search'
    pool=location(root)
    arm=Trial('poolplain',66,1000)
    proof=Path(arm.stem+'.json')
    record=json.loads(proof.read_bytes())
    assert record['arm']=='control' and record['solver_faults']==0
    assert record['reference']['sha']==digest(pool/'reference.pt')
    ref=load(pool/'reference.pt')
    assert ref['model']==SAFETY and record['start']==digest(Path(Path('stable.path').read_text().strip()))
    archive=Path('rollingAudit6000.json')
    data=json.loads(archive.read_bytes())
    assert data['stem']=='SearchRollingS66U6000' and len(data['fits'])==2
    models=[]
    for k in range(3):
        path=(root/'rollouts'/'StableEqual20.pt' if k==0 else
              search/data['stem']/f'risk-{k*64000}.pt')
        assert digest(path)==(SAFETY if k==0 else data['fits'][k-1]['sha'])
        raw=load(path)
        state=raw['model']
        sha=signature(state)
        if k:
            assert data['fits'][k-1]['fit']==raw['summary']
            assert raw['summary']['current']==sha and raw['summary']['previous']==models[-1][0]
        model=Risk(3)
        model.load_state_dict(state)
        models.append((sha,model.eval()))
    rows=[]
    scores=torch.zeros((3,SIZE),dtype=torch.float64)
    for rank,s in enumerate(SEEDS):
        path=pool/f'inputs-{s}.pt'
        assert digest(path)==ref['parts'][rank]
        x=load(path)
        assert x['seed']==s and x['bank']==record['reference']['bank']
        for j,(_,model) in enumerate(models):
            y=predict(model,x['features']).softmax(1)
            if j==0:
                torch.testing.assert_close(y,ref['predictions'][rank],rtol=1.e-5,atol=1.e-6)
                y=ref['predictions'][rank]
            scores[j]+=y[:,1:].double().sum(1)/2.
        del x
        book=record['ranks'][rank]
        path=search/arm.stem/f'control-{s}.pt'
        bills=search/arm.stem/f'coverage-control-{s}.pt'
        assert digest(path)==book['record'] and digest(bills)==book['coverage']
        rec=load(path)
        if not rank:
            p,q=rec['p'].numpy(),rec['q'].numpy()
        else:
            assert np.array_equal(rec['p'].numpy(),p) and np.array_equal(rec['q'].numpy(),q)
        rows.append(labels(rec,load(bills),rank))
    assert torch.equal(scores[0],ref['scores'])
    all_rows,first,info=counts(rows,p,q)
    assert abs(first.sum()+info['unseen_mass']-1)<1.e-10
    report=[]
    for (sha,_),score in zip(models,scores.numpy(),strict=True):
        report.append(dict(model=sha,per_episode=metrics(all_rows,score,p),first_per_slot=metrics(first,score,p)))
    return dict(control=digest(proof),rolling=digest(archive),catalog=ref['bank'],inputs=ref['parts'],
                final_start=32000-350,totals=info,models=report)


if __name__=='__main__':
    assert len(sys.argv)==2
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
