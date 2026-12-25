"""Cost of a locked slot allocation, with per-baseline denominators on every draw."""
import numpy as np

ORDER=('slot','deciles','uniform','original')
COLS=('raw','adam')
REPS=10000
SEED=8025123


def record(v):
    s=float(v.sum())
    a=float(abs(v).sum())
    m=float(abs(v).max())
    return dict(total=s,absolute=a,maximum=m,max_share=m/a if a else None,
                negative=int((v<0.).sum()),effective=float(s*s/(v@v)) if v@v else None)


def evaluate(z,actual,tables):
    idx=z['slot']
    n=len(actual)
    assert set(tables)==set(ORDER)
    assert idx.ndim==1 and 0<=idx.min()<=idx.max()<n
    assert actual.shape==(n,) and np.min(actual)>=.5/n and abs(actual.sum()-1.)<1.e-11
    assert z['values'].shape==(len(idx),2) and np.isfinite(z['values']).all()
    assert z['steps'].shape==idx.shape and np.min(z['steps'])>0.
    assert np.array_equal(np.unique(z['block']),np.arange(288))
    block=z['block']
    cols=[np.bincount(block)]
    reports={}
    for tag in ORDER:
        p=tables[tag]
        assert p.shape==(n,) and p.min()>=.5/n and abs(p.sum()-1.)<1.e-11
        u=p[idx]/actual[idx]
        a=np.column_stack((z['steps']*u,z['values']/u[:,None]))
        assert np.isfinite(a).all()
        cols.extend(np.bincount(block,weights=y) for y in a.T)
        mean=a.mean(0)
        reports[tag]=dict(mass=float(u.mean()),effective=float(u.sum()**2/(u@u)),
                          max_ratio=float(u.max()),max_inverse=float(1./u.min()),
                          terms=[record(v) for v in a.T],means=mean.tolist(),
                          cost=(mean[0]*mean[1:]).tolist())
    rows=np.column_stack(cols)
    assert rows.shape==(288,13)
    return rows,reports


def compare(t):
    assert t.ndim==2 and t.shape[1]==13
    with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
        f=t[:,1:].reshape(len(t),4,3)/t[:,0,None,None]
        j=f[:,:,:1]*f[:,:,1:]
        y=j[:,:1]/j[:,1:]-1.
    ok=(t[:,0]>0)&np.isfinite(t).all(1)&(f>0).all((1,2))&(j>0.).all((1,2))
    ok&=np.isfinite(j).all((1,2))&np.isfinite(y).all((1,2))
    return y,ok


def resample(x,rng,reps):
    assert x.shape==(288,13) and np.isfinite(x).all()
    assert np.all(x[:,0]>0.) and np.equal(x[:,0],np.floor(x[:,0])).all()
    a=np.zeros((reps,x.shape[1]))
    for t in np.split(x,3):
        a+=rng.multinomial(96,np.full(96,1./96),size=reps)@t
    return a


def inference(groups,same=False,reps=REPS,seed=SEED):
    tags=tuple(groups)
    assert len(tags)>0 and reps>1
    rng=np.random.default_rng(seed)
    info=dict(reps=reps,seed=seed,planned=len(tags)*6,same=bool(same))
    point=[]
    draws=[]
    for tag in tags:
        t=np.asarray(groups[tag],dtype=float)
        if same:
            np.testing.assert_array_equal(t[:,1:4],t[:,4:7])
        y,ok=compare(t.sum(0,keepdims=True))
        d,valid=compare(resample(t,rng,reps))
        if not ok.all() or not valid.all():
            return dict(info,valid=False,reason='nonpositive input',source=tag,
                        invalid=int((~valid).sum()),improved=False)
        point.append(y[0])
        draws.append(d)
    y=np.stack(point)
    d=np.stack(draws,axis=1)
    sd=d.std(0,ddof=1)
    use=np.ones_like(y,dtype=bool)
    if same:
        use[:,0]=False
        assert not y[:,0].any() and not d[:,:,0].any()
    if not np.isfinite(sd).all() or (sd[use]<=1.e-12).any():
        return dict(info,valid=False,reason='degenerate bootstrap',improved=False)
    mx=np.abs((d-y)[:,use]/sd[use]).max(1)
    k=float(np.quantile(mx,.95))
    joint=np.stack((y-k*sd,y+k*sd),axis=-1)
    rows={tag:{name:{s:dict(value=float(y[i,j,l]),sd=float(sd[i,j,l]),
                                joint=joint[i,j,l].tolist())
                     for l,s in enumerate(COLS)} for j,name in enumerate(ORDER[1:])}
          for i,tag in enumerate(tags)}
    passed=not same and (joint[:,0,0,1]<0).all() and (joint[:,0,1,0]<=0.).all()
    return dict(info,valid=True,family=int(use.sum()),critical=k,rows=rows,improved=bool(passed))
