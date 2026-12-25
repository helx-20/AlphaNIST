"""Independent reconstruction using NumPy stable ranks and per-schedule history."""
import numpy as np
import torch
from sequence_schedule import REF,FULL,ROOM,POP,PLANS,phases,quota
from early_evidence import signature,outcome
from cycle_factor import FLAGS
from cycle_expand import POLICY

GROUPS=('simultaneous','earlier','later','left_only','right_only')
METRICS=('raw','adam')


def inspect(r,z,early,pilot):
    assert r['early']==early and r['policy']==POLICY and tuple(z['flags'])==FLAGS
    arms=PLANS[:3 if early else 2]
    assert tuple(r['arms'])==arms
    order=z['order'].numpy()
    assert order.dtype==np.int64
    np.testing.assert_array_equal(np.sort(order),np.arange(FULL))
    w=z['origin'].numpy().astype(float)
    length=z['duration'].numpy()
    task=z['task'].numpy()
    slot=z['slot'].numpy()
    assert signature(z['order'],z['origin'],z['task'])==r['assignment']
    assert all(x.shape==(FULL,) for x in (w,length,task,slot))
    assert (w>0.).all() and (w<2.097).all()
    assert (length>0).all() and (length<=350).all()
    assert np.issubdtype(length.dtype,np.integer)
    assert slot.min()>=0 and slot.max()<262144 and np.isin(task,np.arange(5)).all()
    flags=outcome(z['terminal'].numpy())
    assert flags.shape==(FULL,)
    ref=order[:REF]
    q=r['reference']
    assert q['total']==int(length[ref].sum())
    base=np.array([q[k]/REF for k in ('total','raw','adam')])
    assert np.isfinite(base).all()
    pool=order[REF+ROOM:]
    assert len(pool)==POP
    history=np.zeros((FULL,len(arms)),bool)
    cursor=0
    tables=[]
    for t,rec,p in zip(phases(early),r['epochs'],z['panels'],strict=True):
        assert t==p['age']==rec['at']
        assert p['forecast'].shape==(FULL,2) and p['scores'].shape==(FULL,)
        assert p['x'].shape==(FULL,294) and p['value'].shape==(FULL,)
        assert all(torch.isfinite(p[k]).all() for k in ('x','value','scores','forecast','actions','gain'))
        h,time=p['forecast'].numpy().T
        assert h.min()>0 and time.min()>=1. and time.max()<=350.
        score=p['scores'].numpy()
        np.testing.assert_allclose(score,h*w**2/np.maximum(8.,time),rtol=1.e-12,atol=1.e-12)
        eligible=pool[length[pool]>t]
        ranked=eligible[np.argsort(-score[eligible],kind='stable')]
        admitted=np.zeros_like(history)
        available=[]
        for k,n in enumerate(quota(early,t)):
            room=ranked[~history[ranked,k]]
            admitted[room[:n],k]=True
            available.append(len(room))
        assert not np.any(history&admitted)
        history|=admitted
        ids=ranked[admitted[ranked].any(1)]
        use=admitted[ids]
        count=len(ids)
        assert count==rec['union'] and cursor+count<=ROOM
        new=order[REF+cursor:REF+cursor+count]
        cursor+=count
        assert use.sum(0).tolist()==p['selected']==rec['selected']
        assert available==p['available']==rec['available']
        np.testing.assert_array_equal(ids,p['src'])
        np.testing.assert_array_equal(new,p['dst'])
        np.testing.assert_array_equal(use,p['use'])
        assert p['actions'].ndim==3 and p['actions'].shape[:2]==(count,2)
        assert len(p['dist'])==2
        for x in p['dist']:
            assert x.shape==p['actions'].shape and torch.isfinite(x).all()
            torch.testing.assert_close(x[:,0],x[:,1],rtol=0,atol=1.e-5)
        if t<32:
            assert 0<=p['gae_gap']<1.e-5
            if pilot and count:
                assert 0<=p['prefix_gap']<.004
        else:
            assert 'gae_gap' not in p
        rays=np.c_[ids,new]
        post=length[rays]-t
        assert (post>0).all()
        np.testing.assert_array_equal(post,p['steps'])
        assert p['gain'].shape==(count,2)
        x=np.column_stack([post.mean(1),p['gain'].numpy()])
        tables.append(dict(age=np.full(count,t),src=ids,task=task[ids],use=use,vec=x,end=flags[rays],
                           pred=np.column_stack((time[ids],h[ids]*w[ids]**2)),weight=w[ids]))
    n=history.sum(0)
    assert n.tolist()==r['counts'] and n.max()<=192 and r['union']==cursor
    assert not history[order[:REF+ROOM]].any()
    assert bool(r['proof'])==pilot
    if pilot:
        for a in r['proof']:
            assert a['full_gap']==0. and 0<=a['full_relative']<.001 and 0<a['paths']<=REF+2*cursor
    d={k:np.concatenate([u[k] for u in tables]) for k in tables[0]}
    tag=d['age']*FULL+d['src']
    assert len(tag)==len(np.unique(tag))==cursor
    assert np.array_equal(d['use'].sum(0),n)
    return dict(base=base,**d)


def compare(d,left,right):
    # A pair of policy arms. Each source is used at most once per arm.
    ix=np.full((2,FULL),-1,dtype=np.int64)
    for i,j in enumerate((left,right)):
        ids=np.flatnonzero(d['use'][:,j])
        src=d['src'][ids]
        assert len(src)==len(np.unique(src))
        ix[i,src]=ids
    both=(ix[0]>=0)&(ix[1]>=0)
    k=np.flatnonzero(both)
    a,b=ix[:,k]
    earlier=d['age'][a]<d['age'][b]
    later=d['age'][a]>d['age'][b]
    same=~(earlier|later)
    np.testing.assert_array_equal(a[same],b[same])
    def part(i,j):
        x=d['vec'][i].sum(0)
        y=d['vec'][j].sum(0)
        return np.r_[len(i),len(j),x,y]
    single=lambda i:ix[i,(ix[i]>=0)&~both]
    none=k[:0]
    table=np.array([part(a[m],b[m]) for m in (same,earlier,later)]+[part(single(0),none),part(none,single(1))])
    assert table.shape==(5,8)
    np.testing.assert_array_equal(table[0,2:5],table[0,5:8])
    for side,j in enumerate((left,right)):
        mask=d['use'][:,j]
        assert int(mask.sum())==table[:,side].sum()
        np.testing.assert_allclose(d['vec'][mask].sum(0),table[:,2+3*side:5+3*side].sum(0),rtol=2.e-11,atol=1.e-9)
    return table


def vector(d):
    return np.r_[d['base'],(d['use'].T@d['vec']).ravel()/POP]
