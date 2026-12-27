"""Reproduce every pre-action choice from the reset tape and the original, immutable scores."""
import numpy as np
import torch
from cycle_expand import POLICY
from fork_head import forecast
from stream_order import CHECK,CLOCK,FIRST,END,FULL,POP,ROOM,REF,PENALTY,arms
from stream_read import Journal

METRICS=('raw','adam')
GROUPS=('same','earlier','later','only_left','only_right')
AGES=(8,16,24,32,40,64,72,96,104,121,129)


def reference(r,q,j):
    mask=j.on_ref&j.window
    span=j.clocks(mask)
    k=np.lexsort((q['birth'].numpy(),q['lane'].numpy()))
    assert len(k)==len(span)==r['refs']
    w=j.weight[j.slot[mask]]
    for name,x in [('birth',j.start),('lane',j.lane),('slot',j.slot)]:
        np.testing.assert_array_equal(q[name].numpy()[k],x[mask])
    np.testing.assert_array_equal(q['steps'].numpy()[k],span)
    np.testing.assert_array_equal(q['weight'].numpy()[k],w)
    values=q['values'].numpy()
    assert values.shape==(len(span),2) and np.isfinite(values).all()
    return np.r_[len(span),span.sum(),values.sum(0)]


def select(now,age,spare,score,cap,offset,early):
    """Independent implementation. Rows in this array are in ascending lane order."""
    ok=(age>=32)&(age<=128)
    win=np.select([(age>=32)&(age<40),(age>=64)&(age<72),
                   (age>=96)&(age<104),(age>=121)&(age<=128)],[1,2,3,4],0)
    chosen=np.zeros_like(spare)
    def take(j,allowed,k,col=0):
        cand=np.flatnonzero(allowed&spare[:,j])
        rank=np.argsort(-score[cand,col],kind='stable')
        chosen[cand[rank[:k]],j]=True
    take(0,ok,cap)
    take(1,win>0,cap)
    for group in (1,2,3,4):
        n=sum('12131214'[(offset+i)%8]==str(group) for i in range(cap))
        take(2,win==group,n)
    if early:
        n=sum((offset+i)%8==0 for i in range(cap))
        take(3,(age>=early)&(age<early+8),n)
        take(3,ok,cap-n)
    else:
        take(3,ok&(score[:,1]>0.),cap,1)
    assert not (chosen&~spare).any()
    return chosen


def inspect(r,f,j,early,head,audit,variant=None,*,limit=16,checks=CHECK,clock=CLOCK,policy_digest=POLICY,borrow=False):
    methods=variant.names if variant else arms(early)
    assert (r['policy'],r['early'],tuple(r['arms']))==(policy_digest,early,methods)
    assert len(j.pool)==POP
    start=REF
    if borrow:
        from copy import copy
        from loan_order import REFERENCE as start,CHECK as times,CLOCK as events
        assert limit==64 and checks==times and clock==events and r['backward']=='highest'
        j=copy(j)
        j.ref=j.order[:start]
        j.on_ref=j.pos[j.lane]<start
    base=reference(r,f['reference'],j)
    denominator=int((j.window&j.on_pool).sum())
    assert denominator==r['births']
    last=np.full((FULL,len(methods)),-1,dtype=np.int64)
    rows=[]
    cursor=0
    bad=pred_err=0.
    quota=0
    rng=set()
    for t,z in zip(checks,f['panels'],strict=True):
        assert t==z['t'] and z['random'] not in rng
        if t%32==0:
            assert z['random']==f['rng'][t//32]
        rng.add(z['random'])
        pool=j.pool
        where=j.at(t,pool)
        birth=j.start[where]
        age=t-birth
        assert (age>=0).all() and (age<350).all()
        slot=j.slot[where]
        w=j.weight[slot].astype(float)
        if variant:
            h,d,full,gap=variant.forecast(z,pool,age,w,head,audit)
            pred_err=max(pred_err,gap)
        else:
            h,d=z['pred'].numpy()[pool].T
            assert h.shape==d.shape==(POP,) and (h>0.).all() and (d>=1.).all() and (d<=350.).all()
            full=z['scores'].numpy()
            assert full.shape==(FULL,2) and np.isfinite(full).all()
            merit=np.column_stack((h*w*w/np.maximum(8.,d),h*w*w-PENALTY*d))
            np.testing.assert_allclose(merit,full[pool],rtol=2.e-12,atol=1.e-7)
            if audit:
                assert z['x'].shape==(FULL,294) and z['value'].shape==(FULL,)
                # CPU and GPU GEMMs may round differently. The actual rankings below use
                # the stored pre-action GPU scores, including any original exact ties.
                v=z['value'][pool]
                p=forecast(head,z['x'][pool],v,torch.from_numpy(age))
                err=float((p.log()-z['pred'][pool].log()).abs().max())
                assert np.isfinite(err) and err<.1,err
                pred_err=max(pred_err,err)
        n=int((age==0).sum())
        cap=min(limit,n if borrow else n//2)
        assert n==z['fresh'] and cap==z['k']
        free=last[pool]!=birth[:,None]
        assert (last[pool]<=birth[:,None]).all()
        offset=t//32+r['index']+4*r['rank']
        chosen=(variant.choose(z,age,free,full[pool],cap) if variant else
                select(t,age,free,full[pool],cap,offset,early))
        last[pool]=np.where(chosen,birth[:,None],last[pool])
        loc=np.flatnonzero(chosen.any(1))
        src=pool[loc]
        use=chosen[loc]
        np.testing.assert_array_equal(z['src'],src)
        np.testing.assert_array_equal(z['ages'],age[loc])
        np.testing.assert_array_equal(z['use'],use)
        assert use.sum(0).tolist()==z['taken'] and use.sum(0).max()<=cap
        if t<FIRST:
            assert z['dst'].numel()==0
            continue
        assert t in clock and cursor==z['offset']
        quota+=cap
        k=len(src)
        dst=j.order[start+cursor:start+cursor+k]
        np.testing.assert_array_equal(z['dst'],dst)
        ia=j.at(t,src)
        ib=j.at(t,dst)
        end=np.stack([j.end[ia],j.end[ib]],1)
        dt=end-t
        assert (end<=END).all() and (dt>0).all() and (dt+age[loc,None]<=350).all()
        np.testing.assert_array_equal(f['steps'][cursor:cursor+k],dt)
        assert len(z['dist'])==2 and z['actions'].shape==(k,2,8) and torch.isfinite(z['actions']).all()
        for value in z['dist']:
            assert value.shape==z['actions'].shape and torch.isfinite(value).all()
            torch.testing.assert_close(value[:,0],value[:,1],rtol=0.,atol=1.e-5)
        assert 0<=z['error']<1.e-5
        bad=max(z['error'],bad)
        gain=f['gain'][cursor:cursor+k].numpy()
        assert gain.shape==(k,2) and np.isfinite(gain).all()
        pred=(variant.predict(d[loc],h[loc],w[loc]) if variant else
              np.c_[d[loc],h[loc]*w[loc]**2])
        data=dict(age=age[loc],id=birth[loc]*FULL+src,task=j.task[slot[loc]],use=use,
                  steps=dt,weight=w[loc],pred=pred,vec=np.column_stack((dt.mean(1),gain)))
        if variant:
            data.update(variant.credit(f,t,cursor,k,gain))
        rows.append(data)
        cursor+=k
    result={k:np.concatenate([d[k] for d in rows]) for k in rows[0]}
    assert result['use'].sum(0).tolist()==r['counts'] and len(rows)==len(clock)
    assert cursor==r['union']==len(f['steps'])==len(f['gain'])<=ROOM+REF-start
    assert quota<=len(clock)*limit and max(r['counts'])<=quota
    for mask in result['use'].T:
        ids=result['id'][mask]
        assert len(ids)==len(np.unique(ids))
    assert np.unique(np.c_[result['id'],result['age']],axis=0).shape==(cursor,2)
    assert bool(r['proof'])==audit
    for a in r['proof']:
        assert a['full_gap']==0. and 0<=a['full_relative']<.001 and a['paths']>0
    if variant:
        result.update(variant.verify(f,quota,r['counts'],cursor))
    return dict(base=base,denominator=denominator,quota=quota,err=bad,pred_err=pred_err,**result)


def compare(q,a,b):
    ix,iy=[np.flatnonzero(q['use'][:,i]) for i in (a,b)]
    left,right=q['id'][ix],q['id'][iy]
    _,s,t=np.intersect1d(left,right,assume_unique=True,return_indices=True)
    h,k=ix[s],iy[t]
    early=q['age'][h]<q['age'][k]
    late=q['age'][h]>q['age'][k]
    same=~(early|late)
    assert np.array_equal(h[same],k[same])
    def item(i,j):
        return np.r_[len(i),len(j),q['vec'][i].sum(0),q['vec'][j].sum(0)]
    out=[item(h[mask],k[mask]) for mask in (same,early,late)]
    out.extend([item(np.delete(ix,s),ix[:0]),item(iy[:0],np.delete(iy,t))])
    return np.stack(out)


def vector(q):
    return np.r_[q['base'],q['denominator'],(q['use'].T@q['vec']).ravel()]
