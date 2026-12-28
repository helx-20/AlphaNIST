"""Competing endings and exposure at each age, only for fresh training starts."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from return_predict import ends
from fresh_read import collect,TICKS,HALF,LAST
from dense_exposure import WIDTH,digest


def group_lengths(key,clock,prior,roots,failed,width,n):
    close=ends(key,width)
    assert close.shape==prior.shape==clock.shape==key.shape
    assert np.array_equal(key//width,clock)
    # Check *all* failure endpoints, including replays and draws outside the age sample.
    assert (close[:n]>clock[:n]).all()
    assert np.array_equal(close[roots],failed['end']//width+1)
    assert np.array_equal(close[roots]-clock[roots],failed['length'])
    assert np.array_equal(prior[roots],failed['prior'])
    assert (key[roots]%width==failed['end']%width).all()
    length=close[:n]-clock[:n]
    assert ((length>=1)&(length+prior[:n]<=350)).all()
    return length


def summarize(t,task,group,length,outcome,w,count):
    assert t.shape==task.shape==group.shape==length.shape==outcome.shape==w.shape
    assert (w>=0).all() and np.isfinite(w).all() and (count[t]>0).all()
    assert np.all((task>=0)&(task<5)&(group>=0)&(group<6))
    assert np.all((length>=1)&(length<=350)) and np.isin(outcome,[0,1,2,3,4]).all()
    assert np.all((outcome!=4)|(length==350))
    assert np.all((outcome!=1)|(length<=8))
    assert np.all((outcome!=2)|((length>8)&(length<=32)))
    assert np.all((outcome!=3)|(length>32))
    # Replays have zero weight. The outcome 0 in those entries is ignored.
    code=np.where(outcome==0,0,np.where(outcome==4,2,1))
    index=(task*350+(length-1))*3+code
    grouped=task*6+group
    valid=w>0
    def one(x):
        hist=np.bincount(index,weights=x,minlength=5250).reshape(5,350,3)
        def by(mask):
            return np.bincount(grouped,weights=x*mask,minlength=30).reshape(5,6)
        b=np.stack([by(valid),by(length>32),by((length>32)&(code==1))],axis=-1)
        np.testing.assert_allclose(b.sum(1),np.column_stack([hist.sum((1,2)),
            hist[:,32:].sum((1,2)),hist[:,32:,1].sum(1)]),rtol=3e-10,atol=1e-11)
        return hist,b
    a=[one(valid.astype(float)),one(w),one(w/count[t])]
    return np.stack([v for v,_ in a]),np.stack([b for _,b in a])


def review(hist,strata,old):
    assert hist.shape==(3,5,350,3) and strata.shape==(3,5,6,3)
    assert np.isfinite(hist).all() and (hist>=0).all()
    assert np.isfinite(strata).all() and (strata>=0).all()
    assert (hist[:,:,:349,2]==0).all()
    mass=np.array(old['values']).sum(axis=1)
    assert np.array_equal(hist[0].sum((1,2)),mass[0,:,:,1].sum(1))
    assert np.array_equal(hist[0,:,:,1:].sum((1,2)),mass[0,:,:,2].sum(1))
    assert np.array_equal(strata[0,:,:,0],mass[0,:,:,1])
    assert np.array_equal(hist[0],hist[0].round())
    direct=np.stack([hist[1:,:,:,0].sum(2),hist[1:,:,:8,1].sum(2),
          hist[1:,:,8:32,1].sum(2),hist[1:,:,32:,1].sum(2),hist[1:,:,:,2].sum(2)],axis=-1)
    for v,target in [(direct,mass[:,:,:,6:].sum(2)),(strata[1:,:,:,0],mass[:,:,:,3]),
                     (strata[1:,:,:,2],mass[:,:,:,9])]:
        np.testing.assert_allclose(v,target,rtol=3e-10,atol=1e-11)
    for h,b in zip(hist,strata,strict=True):
        np.testing.assert_allclose(b.sum(1),np.column_stack([h.sum((1,2)),h[:,32:].sum((1,2)),
                             h[:,32:,1].sum(1)]),rtol=3e-10,atol=1e-11)


def read(root,k,m):
    original=Path(f'freshMass103{k}{m}.json')
    rows=[]
    def sink(key,t,task,group,prior,ix,d,y,w,count):
        n=len(y)
        length=group_lengths(key,t,prior,ix,d,WIDTH,n)
        assert np.array_equal(w>0,prior[:n]==0)
        assert t[n-1]<=LAST and t[n]>LAST
        rows.append(summarize(t[:n],task,group,length,y,w,count))
    obj=collect(root,k,m,sink)
    assert json.loads(json.dumps(obj))==json.loads(original.read_bytes())
    assert len(rows)==2
    hist=rows[0][0]+rows[1][0]
    strata=rows[0][1]+rows[1][1]
    review(hist,strata,obj)
    return dict(k=k,arm=m,mass=digest(original),ages=[1,350],
                order=['count','draw','tick'],outcomes=['success','safety','timeout'],
                denominators=np.array(obj['denominators']).sum(1).tolist(),
                layers=['fresh','to33','late_safety'],hist=hist.tolist(),strata=strata.tolist())


if __name__=='__main__':
    torch.set_num_threads(2)
    root,end,arm=sys.argv[1:]
    print(json.dumps(read(Path(root),int(end),arm),separators=(',',':'),allow_nan=False))
