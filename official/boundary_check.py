"""Replay a boundary from birth records, independently of the GPU choice and lengths."""
import numpy as np
import torch
from boundary_order import CAP,EDGE,NAMES,REFERENCE
from stream_evidence import reference
from stream_order import FIRST,FULL,POP,END
from refit_head import scores,PRICE
from cycle_expand import POLICY


def positives(pool,age,score):
    assert len(pool)==len(age)==len(score) and (np.diff(pool)>0).all()
    ok=(age>=8)&(age<=EDGE-FIRST)
    high=np.flatnonzero(ok&(score>0.))
    order=high[np.lexsort((pool[high],-score[high]))]
    tied=len(high)>CAP and score[order[CAP-1]]==score[order[CAP]]
    return pool[order[:CAP]],pool[ok&(score<=0.)],len(order),bool(tied)


def check_pair(f,q,j,src,age):
    n=len(src)
    dst=j.order[REFERENCE:REFERENCE+n]
    np.testing.assert_array_equal(q['src'],src)
    np.testing.assert_array_equal(q['dst'],dst)
    np.testing.assert_array_equal(q['ages'],age[src])
    np.testing.assert_array_equal(q['use'],np.ones((n,1),bool))
    dt=np.stack([j.end[j.at(EDGE,s)]-EDGE for s in (src,dst)],1)
    assert (dt>0).all() and (dt+age[src,None]<=350).all() and (dt+EDGE<=END).all()
    np.testing.assert_array_equal(f['steps'],dt)
    assert 0<=q['error']<1.e-5 and len(q['dist'])==2
    for v in [q['actions'],*q['dist']]:
        assert v.shape==(n,2,8) and torch.isfinite(v).all()
    for v in q['dist']:
        torch.testing.assert_close(v[:,0],v[:,1],rtol=0.,atol=1.e-5)
    assert (q['dist'][1]>0).all()
    if n:
        assert (q['actions'][:,0]!=q['actions'][:,1]).any(1).all()
    gain=f['gain'].numpy()
    assert gain.shape==(n,2) and np.isfinite(gain).all()
    return np.column_stack((dt.mean(1),gain))


def low_inputs(z,idx,age,w):
    h,d=z['pred'].numpy()[idx,1].T
    v=z['value'].numpy()[idx]
    out=np.column_stack((age[idx],np.log(w[idx]),np.log(h),np.log(d),v))
    assert np.isfinite(out).all() and out.shape==(len(idx),5)
    return out


def read(r,f,j,head,pilot,u):
    assert (r['policy'],r['early'],tuple(r['arms']))==(POLICY,8,NAMES)
    assert r['backward']=='highest' and len(j.pool)==POP and len(f['panels'])==1
    assert r['births']==int((j.window&j.on_pool).sum()) and bool(r['proof'])==pilot
    j.ref=j.order[:REFERENCE]
    j.on_ref=j.pos[j.lane]<REFERENCE
    core=np.sort(np.r_[j.ref,j.pool])
    assert len(core)==FULL-CAP and (np.diff(core)>0).all()
    q=f['panels'][0]
    assert (q['t'],q['offset'],q['random'])==(EDGE,0,f['rng'][EDGE//32])
    assert q['value'].shape==(FULL,) and torch.isfinite(q['value']).all()
    a=j.at(EDGE,np.arange(FULL))
    age=EDGE-j.start[a]
    w=j.weight[j.slot[a]].astype(float)
    assert (age>=0).all() and (age<350).all() and np.isfinite(w).all() and w.min()>0.
    pred,score=q['pred'].numpy(),q['scores'].numpy()
    assert pred.shape==(FULL,2,2) and score.shape==(FULL,2) and np.isfinite(score).all()
    assert np.isfinite(pred).all() and pred.min()>0 and (pred[:,:,1]>=1).all() and (pred[:,:,1]<=350).all()
    np.testing.assert_allclose(pred[:,:,0]*w[:,None]**2-PRICE*pred[:,:,1],score,rtol=2.e-12,atol=1.e-7)
    gap=0.
    assert ('x' in q)==pilot
    if pilot:
        assert q['x'].shape==(FULL,294)
        v,_=scores(*head,q['x'],q['value'],torch.from_numpy(age),torch.from_numpy(w))
        gap=float((v.log()-q['pred'].log()).abs().max())
        assert np.isfinite(gap) and gap<.1
    pool=j.pool
    src,low,high,tied=positives(pool,age[pool],score[pool,1])
    fresh=int((age[pool]==0).sum())
    assert (q['positive'],q['negative'],q['tied'],q['fresh'],q['k'])==(high,len(low),tied,fresh,CAP)
    assert q['taken']==r['counts']==[len(src)] and r['union']==len(src)
    pair=check_pair(f,q,j,src,age)
    total=int((j.on_pool&(j.start>=FIRST)&(j.start<EDGE)).sum())
    assert high+len(low)<=total
    x=f['reference']
    reference(r,x,j)
    b=x['birth'].numpy()
    span=x['steps'].numpy()
    ids=x['lane'].numpy()
    ref=b<EDGE
    dt=np.where(ref,np.maximum(b+span-EDGE,0),0)
    np.testing.assert_array_equal(f['after'],dt)
    tail=f['suffix'].numpy()
    assert tail.shape==(len(b),2) and np.isfinite(tail).all() and (tail[dt==0]==0).all()
    live=(dt>0)&(b<=EDGE-8)
    np.testing.assert_array_equal(np.sort(ids[live]),np.sort(j.ref[(age[j.ref]>=8)&(age[j.ref]<=32)]))
    np.testing.assert_array_equal(age[ids[live]],EDGE-b[live])
    np.testing.assert_array_equal(x['slot'].numpy()[live],j.slot[a[ids[live]]])
    keep=live&(score[ids,1]<=0.)
    who=ids[keep]
    assert len(who)==len(np.unique(who)) and not np.isin(who,pool).any()
    features=low_inputs(q,who,age,w)
    budget=low_inputs(q,low,age,w)
    values=x['values'].numpy()[ref]
    undo=u[x['slot'].numpy()[ref]]
    base=np.r_[ref.sum(),span[ref].sum(),values.sum(0),undo@span[ref],(values/undo[:,None]).sum(0),total]
    assert len(base)==8 and np.isfinite(base).all()
    return dict(base=base,fit=features,low=budget,tail=np.column_stack((dt[keep],tail[keep])),
                pair=pair,high=high,fresh=fresh,tied=tied,gap=gap,error=q['error'])
