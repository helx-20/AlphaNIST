"""Validate the wiring on the four pre-existing development banks. No test outcome is read."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from route_evidence import read
from route_selection import baseline,checked_grid,direct,same,start
from route_tables import DEV,VALID
from state_risk import digest

NAME='poolplain55'


def counts(y):
    assert np.isin(y,[0,1,2]).all()
    return np.bincount(y,minlength=3).tolist()


def contrast(a,b):
    assert a.shape==b.shape and a.ndim==1
    table=np.bincount(3*a+b,minlength=9).reshape(3,3)
    assert np.array_equal(table.sum(0),counts(b)) and np.array_equal(table.sum(1),counts(a))
    return dict(n=len(a),transition=table.tolist(),net=int((b==0).sum()-(a==0).sum()),
                gains=int(table[1:,0].sum()),losses=int(table[0,1:].sum()))


def coverage(score,length,y,levels):
    """One initial and one running-maximum statistic per episode, restricted to old-policy data."""
    assert score.dtype==np.float32 and length.shape==y.shape and length.min()>=1
    assert len(score)==length.sum() and np.isfinite(score).all()
    offsets=np.r_[0,length.cumsum()[:-1]]
    t=np.arange(len(score))-np.repeat(offsets,length)
    prior=np.repeat(length,length)-1-t>=6
    peak=np.maximum.reduceat(score,offsets)
    lead=np.maximum.reduceat(np.where(prior,score,-1.),offsets)
    x=score[offsets]
    assert np.all(peak>=lead) and np.all(peak>=x) and np.array_equal(lead<0,length<=6)
    def bucket(a,v):
        used=a>v
        return dict(n=int(used.sum()),outcomes=counts(y[used]))
    rows=[]
    for v in levels:
        assert 0<=v<=1
        r=dict(level=v,initial=bucket(x,v),any=bucket(peak,v),early=bucket(lead,v))
        assert r['any']['n']>=max(r['early']['n'],r['initial']['n'])
        rows.append(r)
    return dict(n=len(y),counts=counts(y),mean_score=float(x.mean(dtype=np.float64)),
                first_brier=float(np.square(x.astype(np.float64)-(y!=0)).mean()),levels=rows)


def match(old,new,mix,level):
    """The start-only rule makes a counterfactual prediction. Compare actual replay to it."""
    i,j=same(old,new)
    u,v=same(old,mix)
    same(new,mix)
    common,ni,mi=np.intersect1d(i,u,assume_unique=True,return_indices=True)
    a,b,c=old[1],new[1],mix[1]
    j,v=j[ni],v[mi]
    assert len(common)>0 and np.array_equal(a['lane'][common],c['lane'][v])
    mask=a['start'][common]>level
    assert np.array_equal(c['trace']['initial_new'][v],mask)
    y,z,actual=a['y'][common],b['y'][j],c['y'][v]
    pred=np.where(mask,z,y)
    ln=np.where(mask,b['length'][j],a['length'][common])
    return dict(common=len(common),at_start_new=int(mask.sum()),vs_old=contrast(y,actual),
                vs_new=contrast(z,actual),vs_start_prediction=contrast(pred,actual),
                length_mismatch=int((ln!=c['length'][v]).sum()),
                initially_old=contrast(y[~mask],actual[~mask]),initially_new=contrast(z[mask],actual[mask]))


def run(root):
    grid=Path('routeGrid64.json')
    details=checked_grid(root,grid)
    audit=Path('routeStart64-'+NAME+'.json')
    assert json.loads(audit.read_bytes())==start(root,NAME)
    olds={}
    risk={}
    for s in VALID:
        a,x=read(root,NAME,'step',1.,s,True)
        assert a['routing']['new']==0 and a['routing']['switches']==0
        assert a['spec']['kind']=='validation'
        risk[str(s)]=coverage(x['all'],x['length'],x['y'],details['levels'])
        olds[str(s)]=a
    k=DEV[0]
    old=baseline(root,k)
    new=direct(root,NAME,k)
    assert old[0]==olds[str(k)]
    results={}
    for mode in ('start','step'):
        cur=read(root,NAME,mode,.05,k)
        r=cur[0]['routing']
        assert 0<r['new']<r['actions'] and (r['changed']==0)==(mode=='start')
        results[mode]=dict(stats=cur[0],matched=match(old,new,cur,.05))
    assert results['start']['matched']['at_start_new']==results['step']['matched']['at_start_new']
    return dict(grid=digest(grid),start_check=digest(audit),pilot_level=.05,seed=k,
                old=olds,new=new[0],calibration=risk,checks=results)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
