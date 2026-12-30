"""Joint estimates on all long methods, including conditional gains of restarting."""
from itertools import combinations
import numpy as np
from probe_stats import intervals
from seven_stats import FIRST,LAST,draw_by_task
from fixed_five import TASKS

METHODS=('P','M','MR','C','CR','D','DR','F','A')
PAIRS=tuple(combinations(METHODS,2))
EXTRA=('dose_interaction','contact_interaction')
ENDS=('success','force_1_5','force_6_32','force_33_plus','other_safety','timeout')
N=102400


def contrasts(x):
    assert x.shape[-1]==9 and np.isfinite(x).all()
    v=dict(zip(METHODS,np.moveaxis(x,-1,0),strict=True))
    d={b+'_'+a:v[b]-v[a] for a,b in PAIRS}
    d[EXTRA[0]]=d['DR_D']-d['MR_M']
    d[EXTRA[1]]=d['CR_C']-d['MR_M']
    np.testing.assert_allclose(d[EXTRA[0]],d['DR_MR']-d['D_M'],atol=1e-11)
    np.testing.assert_allclose(d[EXTRA[1]],d['CR_MR']-d['C_M'],atol=1e-11)
    for m in ('A','F'):
        np.testing.assert_allclose(d[m+'_CR'],d[m+'_DR']+d['DR_MR']-d['CR_MR'],atol=1e-11)
    assert len(d)==38
    return d


def windows(x,scaled):
    assert x.shape[-2:]==(1 if scaled else 8,9)
    if scaled:
        return {'endpoint':x[...,0,:]}
    early=x[...,:4,:].mean(-2)
    late=x[...,4:,:].mean(-2)
    return {'first':early,'last':late,'change':late-early}


def effects(x,scaled):
    return {k+'_'+s:y for s,vals in windows(x,scaled).items() for k,y in contrasts(vals).items()}


def distance(avg,items,window):
    """Maximize each candidate's gap to all others including its own exactly zero gap."""
    bounds={m:{m:(0.,0.)} for m in METHODS}
    for a,b in PAIRS:
        v=items[b+'_'+a+'_'+window]
        if v['joint'] is None:
            return None
        l,h=v['joint']
        assert l<=v['pp']<=h and abs(v['pp']-(avg[b]-avg[a]))<1.e-10
        bounds[a][b]=(l,h)
        bounds[b][a]=(-h,-l)
    out={}
    for m,b in bounds.items():
        assert set(b)==set(METHODS)
        low,high=np.max(list(b.values()),axis=0)
        gap=max(avg.values())-avg[m]
        assert low>=0 and low<=gap+1.e-10 and high>=gap-1.e-10
        out[m]=dict(pp=gap,joint=[low,high],excluded_by=[k for k,(l,_) in b.items() if l>0])
    return out


def analyze(y,slots,scaled=False,reps=5000):
    assert type(scaled) is bool
    ages=(100,) if scaled else FIRST+LAST
    seed=979902 if scaled else 979901
    assert y.shape==(*slots.shape,len(ages),9)
    assert y.dtype.kind in 'iu' and slots.shape[:2]==(5,5)
    assert np.isin(y,range(len(ENDS))).all()
    counts=np.stack([(y==k).sum((0,2)) for k in range(len(ENDS))])
    assert counts.shape==(6,5,len(ages),9) and (counts.sum(0)==slots.size//5).all()
    point=counts[0].sum(0)*(100./slots.size)
    matrix=(y==0).reshape(*slots.shape,-1)
    boot=draw_by_task(matrix,slots,reps,seed).mean(0).reshape(reps,len(ages),9)
    dif=effects(point,scaled)
    result=intervals(dif,effects(boot,scaled),tuple(dif))
    assert result['family']==(38 if scaled else 114)
    avg={w:dict(zip(METHODS,v,strict=True)) for w,v in windows(point,scaled).items()}
    gaps={w:distance(v,result['items'],w) for w,v in avg.items() if w!='change'}
    return dict(**result,means=avg,gaps=gaps,ages=ages,methods=METHODS,seed=seed,draws=reps,
                counts=counts.tolist(),classes=ENDS,tasks=TASKS,scaled=scaled,
                trials=slots.size,slots=sum(len(np.unique(i)) for bank in slots for i in bank))
