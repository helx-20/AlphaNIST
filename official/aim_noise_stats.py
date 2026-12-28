"""Same-slot crossover of the learned scale versus all other actor tensors."""
import numpy as np
from probe_stats import intervals

SEED=93261228
FOUR=('native','network_P','network_J','interaction','network','noise',
      'noise_J','noise_P','J_I','J_E','I_E','E_P')
TWO=('J_J0','E_P_early','pull','advice','I_I0','J0_I0','J0_P','raw_J_J0','noise_J_J0')
NAMES=FOUR+TWO
AGES=(74,76,78,80)
ORDER=tuple((k,a) for a in AGES for k in
            (('pp','jj','ee','ii','jp','pj','ip','ep')+(('ss','zz','sp','zp') if a<=76 else ())))
assert len(set(ORDER))==40 and len(set(NAMES))==21


def draw_by_task(matrix,slots,reps):
    """Stratified slot resampling. Each replicate shares all outcomes, methods and ages."""
    assert matrix.ndim==4 and slots.shape==matrix.shape[:-1]
    assert matrix.shape[:2]==(5,5) and np.isin(matrix,[-1,0,1]).all()
    assert slots.dtype.kind in 'iu' and slots.min()>=0 and reps>=100 and reps%100==0
    rng=np.random.default_rng(SEED)
    x=np.zeros((5,reps,matrix.shape[-1]))
    for bank,where in zip(matrix,slots,strict=True):
        for i,(y,key) in enumerate(zip(bank,where,strict=True)):
            unique,inv=np.unique(key,return_inverse=True)
            n=np.bincount(inv)
            sums=np.stack([np.bincount(inv,weights=a) for a in y.T],axis=1)
            for j in range(0,reps,100):
                pick=rng.integers(0,len(n),size=(100,len(n)))
                # Count multiplicities once per block, including slots that never change outcomes.
                copies=np.stack([np.bincount(v,minlength=len(n)) for v in pick]).astype(float)
                denom=copies@n
                assert np.array_equal(denom,n[pick].sum(1))
                x[i,j:j+100]+=(copies@sums)/denom[:,None]
    return x*20.


def effects(x):
    """Accept individual outcomes, descriptive counts or resampled rates."""
    assert x.shape[-1]==len(ORDER) and np.isfinite(x).all()
    def v(key):
        return x[...,[j for j,(n,a) in enumerate(ORDER) if n==key]].astype(float)
    p,j,jp,pj,ip,ep=(v(s) for s in ('pp','jj','jp','pj','ip','ep'))
    t=j-p
    a=jp-p
    b=j-pj
    m=(a+b)/2.
    noise=((j-jp)+(pj-p))/2.
    out=dict(zip(FOUR,(t,a,b,b-a,m,noise,j-jp,pj-p,jp-ip,jp-ep,ip-ep,ep-p),strict=True))
    def equal(u,w):
        np.testing.assert_allclose(u,w,rtol=0.,atol=1.e-11)
    equal(t,m+noise)
    equal(t,a+out['noise_J'])
    equal(t,b+out['noise_P'])
    equal(out['interaction'],out['noise_J']-out['noise_P'])
    equal(a,out['J_I']+out['I_E']+out['E_P'])
    e,i,j,p=(u[...,:2] for u in (ep,ip,jp,p))
    s,z=v('sp'),v('zp')
    raw=v('jj')[...,:2]-v('ss')
    out.update(zip(TWO,(j-s,e-p,(i-e)-(z-p),(j-i)-(s-z),i-z,s-z,s-p,raw,raw-(j-s)),strict=True))
    equal(out['J_J0'],out['E_P_early']+out['pull']+out['advice'])
    equal(out['I_I0'],out['E_P_early']+out['pull'])
    equal(out['J_J0'],out['raw_J_J0']-out['noise_J_J0'])
    return out


CROSS=('pp','pj','jp','jj')


def transitions(y):
    """Four outcomes on the same lane. Retain the full 3x3x3x3 table for each age and task."""
    assert y.ndim==4 and y.shape[:2]==(5,5) and y.shape[3]==len(ORDER)
    assert y.dtype.kind in 'iu' and np.isin(y,[0,1,2]).all()
    cells=[]
    for age in AGES:
        cols=[ORDER.index((key,age)) for key in CROSS]
        arr=np.take(y,cols,axis=-1).astype(np.int64)
        code=arr@np.array([27,9,3,1])
        task=np.stack([np.bincount(code[:,j,:].ravel(),minlength=81) for j in range(5)])
        assert np.all(task.sum(1)==y.shape[0]*y.shape[2])
        cells.append(task)
    return dict(keys=CROSS,cells=np.stack(cells).tolist())


def decode(table,counts):
    assert tuple(table['keys'])==CROSS
    cells=np.asarray(table['cells'])
    assert cells.shape==(4,5,81) and cells.dtype.kind in 'iu' and cells.min()>=0
    codes=np.array(np.unravel_index(np.arange(81),(3,3,3,3)))
    for i,k in enumerate(CROSS):
        for j,a in enumerate(AGES):
            actual=np.stack([cells[j][:,codes[i]==q].sum(1) for q in range(3)])
            np.testing.assert_array_equal(actual,counts[:,:,ORDER.index((k,a))])
    p,pj,jp,j=(codes==0).astype(int)
    maps=dict(native=j-p,network_P=jp-p,network_J=j-pj,noise_P=pj-p,noise_J=j-jp,
              interaction=(j-pj)-(jp-p))
    out={}
    for k,h in maps.items():
        v=cells@h
        out[k]=dict(saved=cells@(h>0),lost=cells@(h<0),net=v)
        if k!='interaction':
            np.testing.assert_array_equal(v,out[k]['saved']-out[k]['lost'])
    np.testing.assert_array_equal(out['interaction']['net'],out['noise_J']['net']-out['noise_P']['net'])
    return out


def estimate(y,slots,reps=5000):
    assert y.shape==slots.shape+(len(ORDER),) and y.shape[:2]==(5,5)
    assert y.dtype.kind in 'iu' and np.isin(y,[0,1,2]).all()
    count=np.stack([(y==i).sum((0,2)) for i in (0,1,2)])
    assert count.shape==(3,5,40) and (count.sum(0)==slots.size//5).all()
    raw=effects(count[0].sum(0))
    # Check the identities on each paired individual outcome, before any summation.
    for row in y:
        effects(row==0)
    points={k:u.mean()*100./slots.size for k,u in raw.items()}
    samples=effects(draw_by_task(y==0,slots,reps).mean(0))
    draws={k:u.mean(-1) for k,u in samples.items()}
    stats=intervals(points,draws,NAMES)
    assert stats['family']==21 and all(x['direction']!='undefined' for x in stats['items'].values())
    detail=[]
    for part in count:
        detail.append({k:z.tolist() for k,z in effects(part).items()})
    for k in NAMES:
        assert np.max(np.abs(sum(np.asarray(part[k]) for part in detail)))==0
    return dict(cross=transitions(y),ages=list(AGES),seed=SEED,reps=reps,order=ORDER,counts=count.tolist(),
                detail=detail,stats=stats,network_win=all(stats['items'][k]['direction']=='positive'
                                     for k in ['network_P','network_J']),
                split_win=stats['items']['J_J0']['direction']=='positive')
