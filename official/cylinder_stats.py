"""Check lateral velocity at the bottom of a 4 mm-radius rod; do not infer the contact point."""
import numpy as np


def magnitude(x):
    return np.linalg.norm(x,axis=1)


def range3(values):
    if len(values)==0:
        return []
    x=np.asarray(values)
    assert np.isfinite(x).all()
    return np.quantile(x,[0,.5,1]).tolist()


def rolling(com,clock):
    assert com.shape==(len(clock),9) and np.isfinite(com).all()
    v=com[:,3:5].astype(float)*1000
    # With r = (0, 0, -R), v + omega x r = (vx - R*wy, vy + R*wx).
    circumference=com[:,[7,6]].astype(float)*[4.,-4.]
    h=com[:,2].astype(float)*1000
    speed=magnitude(v)
    active=(clock>=25)&(clock<=100)&(h>=3.5)&(h<=4.5)&(speed>=1.)
    err=magnitude(v[active]-circumference[active])
    frac=err/speed[active]
    return active,err,frac


def summarize(data,n,y,code):
    x=data['path']
    end=n.cumsum()
    start=end-n
    assert len(x)==end[-1] and np.isfinite(x).all() and len(y)==len(n)==len(code)
    assert x.shape[1]==21 and n.min()>0
    mark=np.repeat(np.arange(len(n)),n)
    tick=np.arange(len(x))-start[mark]+1
    root=x[:,12:15].astype(float)*1000
    grip=magnitude(x[:,8:11].astype(float))*1000
    grip0=magnitude(data['start'][:,6:9].astype(float))*1000
    close=np.minimum(np.minimum.reduceat(grip,start),grip0)
    finish=root[end-1]
    cross=finish[:,0]<0
    assert (y[cross,3]).all()
    sel=n>=25
    drop=root[start[sel]+24,0]-finish[sel,0]
    com=data['com'].astype(float)
    assert len(com)==len(root)
    valid,err,frac=rolling(com,tick)
    active=np.bincount(mark[valid],minlength=len(n))
    val=np.bincount(mark[valid],weights=frac,minlength=len(n))
    steps=(tick>=25)&(tick<=100)
    by_step=[]
    for t in (1,4,8,16,24,25,50,75,100,125,150,175,200,250,300,350,375):
        ix=tick==t
        v=com[ix,3:5].astype(float)*1000
        by_step.append(dict(step=t,n=int(ix.sum()),x=range3(root[ix,0]),y=range3(root[ix,1]),
                            z=range3(root[ix,2]),gap=range3(grip[ix]),vx=range3(v[:,0]),
                            speed=range3(magnitude(v))))
    return dict(n=len(n),counts=np.bincount(code,minlength=5).tolist(),flags=y.sum(0).tolist(),
                gap=range3(close),far=int((close>150).sum()),negative=int(cross.sum()),
                cross_tick=range3(n[cross]),first25=int(sel.sum()),travel=range3(drop),over20=int((drop>=20).sum()),
                clock=int(steps.sum()),within=int(valid.sum()),lanes=int((active>0).sum()),
                force=float(x[:,7].max()),speed=range3(magnitude(com[valid,3:5])*1000),
                speed_x=range3(com[valid,3]*1000),height=range3(com[valid,2]*1000),slip=range3(err),
                frac=range3(frac),small=int((frac<=.1).sum()),lane_mean=range3(val[active>0]/active[active>0]),
                table=by_step)
