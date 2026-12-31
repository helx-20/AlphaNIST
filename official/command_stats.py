"""Ratio influence for repeatability through the reference stopping time, with two dependent tapes."""
import numpy as np
from rapid_stats import paired

SEED=120749
WINDOWS=('all','one','2to8','9to32','33plus','9plus','not_force')
NAMES=('early_force','same_force','success','other','unresolved')
CHECKS=(('all','exact'),('9plus','exact'),('all','by'),('9plus','by'),('not_force','by'))


def window(k,f,t):
    d={'one':t==1,'2to8':(2<=t)&(t<=8),'9to32':(9<=t)&(t<=32),'33plus':t>=33,'9plus':t>=9,'all':t>0}
    return ~f if k=='not_force' else f&d[k]


def outcomes(t,again):
    m,c=again
    assert t.shape==m.shape==c.shape and np.isin(c,range(5)).all()
    assert 1<=min(m.min(),t.min())<=max(m.max(),t.max())<=375
    now=(c==1)|(c==2)
    # Do not look beyond t when scoring the replay.
    return np.select([m>t,now&(m<t),now,c==0],[4,0,1,2],3).astype(np.int8)


def ratios(items,unit,layers,draws):
    names=[]
    z=[]
    points=[]
    for tag,(v,den) in items.items():
        assert den.shape==unit.shape and den.sum()>0
        for k,w in (('C',v[0]),('O',v[1]),('delta',v[1]-v[0])):
            p=w.sum()/den.sum()
            names.append(tag+'_'+k)
            z.append((w-p*den)*(100./den.sum()))
            points.append(float(100*p))
    meta,ci=paired(np.column_stack(z),unit,layers,SEED,draws)
    assert len(ci)==len(points)==15
    d={}
    for k,b,p in zip(names,ci,points,strict=True):
        assert abs(b['diff'])<=1.e-9
        d[k]=dict(point=p,se=float(b['se']),interval=None if b['interval'] is None else
                  [float(p+b['interval'][j]-b['diff']) for j in (0,1)])
    return meta,d


def analyze(rows,unit,layers,draws=10000):
    assert set(rows)==set('aco')
    t,c=rows['a']
    assert t.shape==c.shape==(len(unit),2) and (t>=1).all() and (t<=375).all()
    assert np.isin(c,range(5)).all()
    f=(c==1)|(c==2)
    y=[outcomes(t,rows[mode]) for mode in 'co']
    view={}
    for k in WINDOWS:
        mask=window(k,f,t)
        mat=np.bincount(5*y[0][mask]+y[1][mask],minlength=25).reshape(5,5)
        assert mat.sum()==mask.sum()
        view[k]=dict(n=int(mask.sum()),trials=int(mask.any(1).sum()),units=len(np.unique(unit[mask.any(1)])),
                     table=mat.tolist(),C=mat.sum(1).tolist(),O=mat.sum(0).tolist())
    assert view['all']['n']+view['not_force']['n']==2*len(unit)
    assert np.array_equal(sum(np.array(view[k]['table']) for k in WINDOWS[1:5]),view['all']['table'])
    items={}
    for k,when in CHECKS:
        hit=window(k,f,t)
        h=np.asarray([(hit&((a==1) if when=='exact' else (a<2))).sum(1) for a in y])
        items[k+'_'+when]=(h,hit.sum(1))
    meta,test=ratios(items,unit,layers,draws)
    for k in items:
        assert abs(test[k+'_O']['point']-test[k+'_C']['point']-test[k+'_delta']['point'])<1.e-10
    return dict(n=len(unit),windows=view,labels=NAMES,family=len(test),meta=meta,items=test)
