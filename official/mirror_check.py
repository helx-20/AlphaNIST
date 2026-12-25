"""Independent schedule replay, action checks, and paired costs from physical resets."""
import numpy as np
import torch
from refit_check import Replay
from stream_order import FULL,REF,FIRST,END,ROOM,CHECK,CLOCK
from stream_evidence import reference
from cycle_expand import POLICY
from mirror_order import NAMES,MAX


def assignment(j,t,full,last,cap):
    pool=j.pool
    where=j.at(t,pool)
    begin=j.start[where]
    age=t-begin
    assert (age>=0).all() and (age<350).all() and (last<=begin).all()
    fresh=int((age==0).sum())
    limit=min(cap,fresh//2)
    valid=(age>=8)&(age<=128)&(begin!=last)
    eligible=np.flatnonzero(valid)
    score=full[pool,1]
    order=eligible[np.lexsort((pool[eligible],-score[eligible]))]
    tie=bool(0<limit<len(order) and score[order[limit-1]]==score[order[limit]])
    hit=np.sort(order[score[order]>0][:limit])
    last[hit]=begin[hit]
    return hit,len(eligible),tie,fresh,limit


def action(z,n):
    assert len(z['dist'])==2 and z['actions'].shape==(2*n,2,8)
    mu,sd=z['dist']
    for a in (mu,sd,z['actions']):
        assert a.shape==(2*n,2,8) and torch.isfinite(a).all()
        assert torch.equal(a[::2,0],a[1::2,0])
    for a in (mu,sd):
        torch.testing.assert_close(a[:,0],a[:,1],rtol=0.,atol=1.e-5)
    assert (sd>0).all()
    # The exact equality on latent normals is checked at draw time. Allow for float action rounding.
    error=(z['actions'][::2].double()-mu[::2].double())/sd[::2].double()
    gap=error.sum(1).abs()
    tol=4*torch.finfo(mu.dtype).eps*((mu[::2].abs()+z['actions'][::2].abs())/sd[::2]).sum(1)
    assert (gap<=tol+1.e-10).all()
    return float(gap.max()) if n else 0.


def coupling(d,steps,lanes):
    assert torch.equal(d['lanes'],torch.from_numpy(lanes))
    assert d['log_prob']==0.
    states=d['states']
    assert states.ndim==3 and states.shape[:2]==(END-FIRST,2) and states.dtype==torch.uint8
    assert (states[:,0]!=states[:,1]).any(1).all()
    assert torch.unique(states[:,0],dim=0).shape[0]==END-FIRST
    assert torch.equal(d['paired'],torch.from_numpy(steps[:,:2].min(1)))
    out=d['outcomes'].numpy()
    assert out.shape==steps.shape and np.isin(out,(0,1,2)).all()
    m=d['moments'].numpy()
    assert m.shape==(16,8) and np.isfinite(m).all()
    assert (m[0]==steps.min(1).sum()).all()
    for i,k in ((1,2),(4,5),(8,9)):
        np.testing.assert_array_equal(m[i],(-1 if i!=4 else 1)*m[k])
    np.testing.assert_array_equal(m[4],-m[7])
    assert (m[[4,6,11,13,15]]>=0.).all()
    return out,m


def inspect(r,f,j,head,pilot):
    assert (r['policy'],r['early'],tuple(r['arms']))==(POLICY,8,NAMES)
    assert r['backward']=='highest' and bool(r['proof'])==pilot
    base=reference(r,f['reference'],j)
    denominator=int((j.window&j.on_pool).sum())
    assert denominator==r['births']
    pool=j.pool
    last=np.full(len(pool),-1,np.int64)
    coins=np.random.default_rng(7700000+20*r['index']+r['rank']+7).integers(0,2,ROOM//2,dtype=np.uint8)
    cur=quota=0
    used=set()
    rows=[]
    bad=pred_err=rounding=0.
    forecast=Replay()
    for t,z in zip(CHECK,f['panels'],strict=True):
        assert t==z['t'] and z['random'] not in used
        if not t%32:
            assert z['random']==f['rng'][t//32]
        used.add(z['random'])
        where=j.at(t,pool)
        birth=j.start[where]
        age=t-birth
        slot=j.slot[where]
        weight=j.weight[slot].astype(float)
        h,d,full,gap=forecast.forecast(z,pool,age,weight,head,pilot)
        pred_err=max(gap,pred_err)
        hit,count,tie,fresh,limit=assignment(j,t,full,last,MAX)
        s=pool[hit]
        n=len(s)
        assert (z['eligible'],z['tied'],z['fresh'],z['k'])==(count,tie,fresh,limit)
        np.testing.assert_array_equal(z['src'],np.repeat(s,2))
        np.testing.assert_array_equal(z['ages'],np.repeat(age[hit],2))
        assert z['taken']==[n]*3 and z['use'].shape==(n,3) and z['use'].all()
        if t<FIRST:
            assert z['dst'].numel()==z['coins'].numel()==0
            continue
        assert t in CLOCK and z['offset']==cur
        quota+=limit
        d=j.order[REF+cur*2:REF+(cur+n)*2].reshape(-1,2).copy()
        coin=coins[cur:cur+n]
        d[coin==1]=d[coin==1,::-1]
        np.testing.assert_array_equal(z['coins'],coin)
        np.testing.assert_array_equal(z['dst'],d.ravel())
        lanes=np.column_stack((s,d))
        loc=j.at(t,lanes.ravel()).reshape(-1,3)
        dt=j.end[loc]-t
        assert (dt>0).all() and (j.end[loc]<=END).all() and (dt+age[hit,None]<=350).all()
        np.testing.assert_array_equal(dt,f['steps'][cur:cur+n])
        assert 0<=z['error']<1.e-5
        bad=max(bad,z['error'])
        rounding=max(rounding,action(z,n))
        rows.append(np.column_stack((birth[hit]*FULL+s,t+np.zeros_like(s),age[hit],j.task[slot[hit]],lanes)))
        cur+=n
    assert cur==r['union']==len(f['steps'])==len(f['gain'])<=ROOM//2
    assert r['counts']==[cur]*3 and cur<=quota<=len(CLOCK)*MAX and len(rows)==len(CLOCK)
    records=np.vstack(rows)
    assert len(set(records[:,0]))==len(records)
    steps=f['steps'].numpy()
    outcome,moments=coupling(f['coupling'],steps,records[:,4:])
    assert ((steps+records[:,2,None]==350)|(outcome!=2)).all()
    gain,bands=f['gain'].numpy(),f['bands'].numpy()
    assert gain.shape==(cur,3,2) and bands.shape==(cur,3,4,2)
    assert np.isfinite(gain).all() and np.isfinite(bands).all()
    np.testing.assert_allclose(bands.sum(2),gain,rtol=1.e-10,atol=1.e-7)
    assert (bands[records[:,1]%32==0,:,0]==0.).all()
    return dict(base=base,denominator=denominator,quota=quota,err=bad,pred_err=pred_err,rounding=rounding,
                gain=gain,bands=bands,steps=steps,task=records[:,3],moments=moments,outcome=outcome)
