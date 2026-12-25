"""Collect onset-only covariates and re-check the full span accounting for every cut."""
import numpy as np
from stop_policy import features,PRICE
from stream_order import FIRST,CLOCK


def live_counts(steps,offset):
    assert steps.shape==(len(offset),2) and (steps>=1).all()
    # A terminal/reset on the last action of a segment leaves no live branch at its close.
    limit=offset[:,None]+np.arange(3)[None,:]*32
    return (steps[:,None,:]>limit[:,:,None]).sum(2)


def observations(z,j,data):
    flags,offset,full,short=data
    items=[u for u in z['panels'] if u['t']>=FIRST]
    assert tuple(u['t'] for u in items)==CLOCK
    out=[]
    for u in items:
        src=u['src'].numpy()
        t=u['t']
        at=j.at(t,src)
        w=j.weight[j.slot[at]].astype(float)
        age=t-j.start[at]
        np.testing.assert_array_equal(age,u['ages'].numpy())
        gain,length=u['pred'].numpy()[src,1].T
        gain=gain*w**2
        score=u['scores'].numpy()[src,1]
        np.testing.assert_allclose(gain-PRICE*length,score,rtol=2.e-12,atol=1.e-7)
        assert (score>0.).all()
        out.append(features(w,age,np.full_like(age,32-t%32),gain,length))
    x=np.vstack(out)
    steps=z['steps'].numpy()
    alive=live_counts(steps,offset)
    np.testing.assert_array_equal(alive,live_counts(steps[:,::-1],offset))
    np.testing.assert_array_equal(x[:,5],offset)
    s=full[:,0:1]-short[:,:,0]
    r=z['residual'].numpy()
    assert s.shape==alive.shape==(len(x),3) and r.shape==(len(x),3,2)
    assert not (s<0.).any() and (s[:,1:]<=s[:,:-1]).all()
    assert np.array_equal(alive>0,s>0.) and not r[alive==0].any()
    np.testing.assert_array_equal(short[:,:,1:],full[:,None,1:]-r)
    return flags,x,alive,s,r,full


def concatenate(entries,base):
    m=len(base['measure'])
    assert len(entries)==2*m
    a=np.asarray(base['measure'])
    b=np.asarray(base['edge_rows']).reshape(m,2,3,3)
    flags,x,alive,s,r,full=(np.concatenate(c) for c in zip(*entries,strict=True))
    index=np.repeat(np.arange(m*2)//2,[len(e[0]) for e in entries])
    assert x.shape==(len(index),6) and len(index)==base['detail']['union']
    assert flags.shape==(len(index),2)
    assert tuple(base['arms'])==('cap4','cap8','cap16','cap32') and a.shape==(m,17)
    items={}
    for u,cap in enumerate(('16','32')):
        ids=flags[:,u]
        assert ids.sum()==base['release'][cap]['full']['n']==base['detail']['schedules'][base['arms'][u+2]]['n']
        q=index[ids]
        smooth=full[ids,None,:]-np.concatenate((s[ids,:,None],r[ids]),2)
        whole=np.zeros((m,3))
        edge=np.zeros((m,3,3))
        np.add.at(whole,q,full[ids])
        np.add.at(edge,q,smooth)
        np.testing.assert_allclose(whole,a[:,11+u*3:14+u*3],rtol=1.e-10,atol=1.e-8)
        np.testing.assert_allclose(edge,b[:,u],rtol=1.e-10,atol=1.e-8)
        items[cap]=dict(index=q,x=x[ids],alive=alive[ids],s=s[ids],r=r[ids],full=full[ids])
    return items
