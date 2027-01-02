"""Paired initial-state bootstrap on two validation banks. No policy selection."""
import numpy as np
from bridge_stats import intervals

METHODS={'norm':('fnhz','fnhd','fnhb'),'start':('fcjz','fcjd','fcha'),'split':('ffjz','ffjd','ffhb')}
BETAS=('off','small','full')
ARMS=tuple(v for arms in METHODS.values() for v in arms)
MODES=('new','high')
STEPS=(200,400,600,800,1000)
AGES=(*STEPS,'change')
PAIRS=('off_base','small_base','full_base','off_full','small_full','off_small')
SEED=1444201


def resample(keys,values,n,seed):
    """Use the same bootstrap multiplicities for all models. Each draw has its own denominator."""
    assert keys.shape[:2]==(2,5) and keys.ndim==3 and keys.dtype.kind in 'iu'
    assert n>=100 and n%100==0 and keys.min()>=0
    assert values.shape[:-1]==keys.shape and np.isin(values,[0,1]).all()
    sums=np.zeros((n,values.shape[-1]))
    denom=np.zeros(n)
    rng=np.random.default_rng(seed)
    distinct=[]
    for bank,v in zip(keys,values,strict=True):
        assert sum(len(np.unique(k)) for k in bank)==len(np.unique(bank))
        for key,y in zip(bank,v,strict=True):
            unique,inv=np.unique(key,return_inverse=True)
            count=len(unique)
            distinct.append(count)
            weight=np.bincount(inv)
            fail=np.zeros((count,len(y[0])))
            np.add.at(fail,inv,y)
            for i in range(0,n,100):
                pick=rng.integers(count,size=(100,count))
                copies=np.stack([np.bincount(x,minlength=count) for x in pick]).astype(float)
                mass=copies@weight
                assert np.array_equal(mass,weight[pick].sum(1))
                sums[i:i+100]+=copies@fail
                denom[i:i+100]+=mass
    return sums/denom[:,None],distinct


def contrasts(fail):
    out={}
    for method,arms in METHODS.items():
        for code in MODES:
            prefix=method+'_'+code+'_'
            for t in STEPS:
                p={b:fail[t,v,code] for b,v in zip(BETAS,arms,strict=True)}
                p['base']=fail['base']
                for pair in PAIRS:
                    lhs,rhs=pair.split('_')
                    out[prefix+str(t)+'_'+pair]=100*(p[rhs]-p[lhs])
            for pair in PAIRS:
                out[prefix+'change_'+pair]=out[prefix+'1000_'+pair]-out[prefix+'200_'+pair]
    assert len(out)==216
    return out


def analyze(slots,base,results,reps=5000):
    assert slots.shape==base.shape and base.shape[:2]==(2,5)
    assert set(results)=={(t,v,c) for v in ARMS for c in MODES for t in STEPS}
    original={'base':base,**results}
    assert all(y.shape==slots.shape and np.isin(y,[0,1,2]).all() for y in original.values())
    values=np.stack([y!=0 for y in original.values()],axis=-1)
    point=contrasts(dict(zip(original,values.mean((0,1,2)),strict=True)))
    draws,unique=resample(slots,values,reps,SEED)
    joint=intervals(point,contrasts(dict(zip(original,draws.T,strict=True))),list(point))
    assert joint['family']==216
    stats={}
    for k,y in original.items():
        name='base' if k=='base' else k[1]+str(113000+k[0])+'_'+k[2]
        bins=np.bincount(y.ravel(),minlength=3)
        saved=int(((base!=0)&(y==0)).sum())
        lost=int(((base==0)&(y!=0)).sum())
        assert saved-lost==int(bins[0]-(base==0).sum())
        stats[name]=dict(counts=bins.tolist(),saved=saved,lost=lost,
                         task_success=(y==0).sum((0,2)).tolist(),bank_success=(y==0).sum((1,2)).tolist())
    return dict(episodes=slots.size,unique=unique,reps=reps,seed=SEED,stats=stats,paired=joint)
