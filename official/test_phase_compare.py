"""Synthetic trial tables, paired bootstraps, compiler labels and invalid cases."""
import numpy as np
from phase_compare import analyze,contrast,ORDER,TRIALS,EFFECTS,PATHS,draw_by_task,SEED
from phase_panel import ARMS,new
from phase_source import key,parse,device


def reject(fn,*args):
    try:fn(*args)
    except (AssertionError,KeyError):return
    raise AssertionError('invalid input passed')


def test():
    for c in ARMS:
        for k in (87,88):
            m=ARMS[c]
            l=key(86,m,k)
            assert parse(l)==(86,m,k)
            assert [device(l,v) for v in new.SEEDS]==new.CARDS
            for v in 'NS' if k==88 else 'N':
                stage=c+v+str(k)
                z=new.key(stage)
                assert new.label(stage)==l and new.ratio(z)==(1 if v=='N' else .6)
            reject(new.key,c+'S87')
    for q in ('p88wpick87','y88phasewr86','y88phaserw89','y88phasewr87t','y88wpick87'):
        reject(parse,q)
    g=np.random.default_rng(51802)
    x=g.normal(size=(17,12))
    v=contrast(x)
    assert len(v)==20
    a=x.reshape(17,3,4)
    for t,b in zip((*TRIALS,'N'),[*np.moveaxis(a,1,0),a[:,:2].mean(1)],strict=True):
        for m,n in EFFECTS:
            expected=b[:,list(PATHS).index(m)]-b[:,list(PATHS).index(n)]
            np.testing.assert_allclose(v[f'{m}_{n}_{t}'],expected,atol=1e-14)
        np.testing.assert_allclose(v['interaction_'+t],b@np.array([1,-1,-1,1]),atol=1.e-14)
    ix=np.broadcast_to(np.array([0,0,1,2,2,2,3,3,4,4]),(5,5,10))
    y=g.integers(0,4,size=(*ix.shape,len(ORDER)))
    d=analyze(y,ix,100)
    assert d['family']==20 and d['slots']==125
    for j in TRIALS:
        for m,n in EFFECTS:
            a=y[...,ORDER.index((j,m))]
            b=y[...,ORDER.index((j,n))]
            r=np.array(d['transitions'][f'{m}_{n}_{j}'])
            for i in range(4):
                for k in range(4):
                    assert np.array_equal(r[:,i,k],((a==k)&(b==i)).sum((0,2)))
    x=np.zeros((5,100,12))
    rng=np.random.default_rng(SEED)
    for bank in range(5):
        for task in range(5):
            draw=rng.integers(0,5,size=(100,5))
            for i,r in enumerate(draw):
                selected=np.concatenate([np.where(ix[bank,task]==j)[0] for j in r])
                x[task,i]+=(y[bank,task,selected]==0).mean(0)*20.
    np.testing.assert_allclose(x,draw_by_task(y==0,ix,100),atol=1e-10)
    z=analyze(np.zeros_like(y),ix,100)
    assert len(z['zero'])==20 and not z['retained']
    reject(analyze,y+1,ix,100)
    print('6 legal variants, 20 contrasts, 12 transition tables, 100 explicit slot draws and zero variance checked')


if __name__=='__main__':
    test()
