"""Post-hoc decomposition of the specified H versus P difference on the same starts."""
from pathlib import Path
from itertools import permutations,product
import sys,json
import numpy as np
import torch
from scipy.special import logit
from threadpoolctl import threadpool_limits
from visit_measure import fraction,fit,forecast,measure
from visit_force import BASE,digest,value,FIRST,ARCHIVE,LATER,setup,take

ORIGINAL='7582c44ab74e9b6c35a7486b4496c97553d284e554b46e28ed0b55e8bad5bdc2'
FACES=('root','calibration','history','cost')
KEYS=('H_P','S_P','H_S','D_S','D_P')
SEED=1057311


def weights():
    # Four ordered effects. Calibration precedes adding prior experience to the logit.
    keys=list(product(range(2),range(3),range(2)))
    eye=dict(zip(keys,np.eye(len(keys)),strict=True))
    w=[]
    for path in permutations(range(4)):
        if path.index(1)>path.index(2):
            continue
        v=[0,0,0]
        a=np.zeros((4,len(eye)))
        for j in path:
            old=eye[tuple(v)]
            v[(0,1,1,2)[j]]+=1
            a[j]=eye[tuple(v)]-old
        assert v==[1,2,1] and np.array_equal(a.sum(0),eye[tuple(v)]-eye[(0,0,0)])
        w.append(a)
    assert len(w)==12
    return keys,np.stack(w)


def stats(task,prob,scores,code,n,ref):
    take=(code>=0).all(0)
    def get(s,r):
        return measure(task[take],s[take],r[take],code[:,take],n[:,take])
    keys,w=weights()
    data=[]
    detail={}
    for z,r,c in keys:
        score=prob[r]**(.5 if z else 1.)
        if c:
            score=score/np.sqrt(scores['cost'])
        k=''.join(map(str,(z,r,c)))
        d=get(score,prob[r])
        data.append(d)
        detail[k]=d[2]
    for j,k in [('000','P'),('121','H')]:
        for h in ['variance','draw','cost','mean','ratio','nll','per_step','second']:
            np.testing.assert_allclose(detail[j][h],ref['methods'][k][h],atol=1.e-11,rtol=1.e-9)
    assert ref['n']==take.sum()
    d=get(scores['D'],scores['predictD'])
    assert np.isclose(d[0][2],ref['methods']['D']['variance'])
    x=np.array([v[0][2] for v in data]+[d[0][2]])
    grad=np.column_stack([v[1][:,2] for v in data]+[d[1][:,2]])
    # Common denominator P for all four terms. Individual direct comparisons use their own denominator.
    base=keys.index((0,0,0))
    h=keys.index((1,2,1))
    s=keys.index((1,0,0))
    steps=w@x[:-1]/x[base]*100.
    assert np.allclose(steps.sum(1),100*(x[h]/x[base]-1.))
    m=w.mean(0)
    coef=np.zeros((4,len(x)))
    coef[:,:-1]=m*100./x[base]
    y=steps.mean(0)
    coef[:,base]-=y/x[base]
    rows=grad@coef.T
    values=list(y)
    columns=list(rows.T)
    for i,j in [(h,base),(s,base),(h,s),(-1,s),(-1,base)]:
        values.append(100*(x[i]/x[j]-1.))
        columns.append((100/x[j])*(grad[:,i]-x[i]/x[j]*grad[:,j]))
    assert np.allclose(rows.sum(1),columns[4],atol=1.e-12)
    expand=np.zeros((len(task),len(values)))
    expand[take]=np.column_stack(columns)
    return np.array(values),expand,dict(stats=detail,paths=steps)


def intervals(parts,reps=10000):
    z=np.stack([t[0] for t in parts])
    v=np.r_[z.ravel(),z.mean(0)]
    s=np.stack([t[1] for t in parts])
    g=np.column_stack([*s,s.mean(0)])
    names=[f'{k}_{t}' for k in (108,112,116,'mean') for t in (*FACES,*KEYS)]
    se=np.linalg.norm(g,axis=0)
    assert len(names)==len(se)==36 and se.min()>0 and np.isfinite(v).all()
    g/=se
    rng=np.random.default_rng(SEED)
    peak=[]
    for j in range(0,reps,80):
        r=rng.integers(2,size=(min(80,reps-j),len(g)),dtype=np.int8)*2-1
        peak.extend(np.max(np.abs(r@g),1))
    q=float(np.quantile(peak,.95,method='higher'))
    a={k:dict(value=x,se=t,joint=[x-q*t,x+q*t]) for k,x,t in zip(names,v,se,strict=True)}
    return dict(count=reps,seed=SEED,critical=q,tests=a)


def run(root):
    f=BASE/'visitForce105.json'
    assert digest(f)==ORIGINAL
    ref=json.loads(f.read_bytes())
    assert all(digest(BASE/k)==h for k,h in ref['scripts'].items())
    idx,cells,models,v,q,proof=setup(root)
    assert value(proof)==ref['audit']
    for k in models:
        for a,b in zip(models[k],ref['models'][k],strict=True):
            np.testing.assert_allclose(a['beta'],b['beta'],rtol=1.e-8,atol=2.e-10)
    old=root/'peak125/visits125span.npz'
    assert digest(old)==ARCHIVE
    y,_=take(old,cells)
    all_tasks=cells[idx]%5
    first=np.arange(len(idx))<FIRST
    u=first&(y[:,idx]>=0).all(0)
    x=logit(fraction(q['P']))[:,None]
    fit_risk=np.zeros(len(idx))
    calibrations=[]
    for t in range(5):
        use=u&(all_tasks==t)
        a=fit(x[use],(y[:,idx[use]]>0).mean(0))
        assert a['n']==proof['training'][t]
        calibrations.append(a)
        j=all_tasks==t
        fit_risk[j]=forecast(x[j],a)[0]
    # Recover exactly the same fixed predicted duration used in the sealed H/E/D fits.
    cost=v['H']/(q['H']**2)
    np.testing.assert_allclose(cost,v['D']/(q['D']**2))
    task=all_tasks[~first]
    selectors={k:r[~first] for k,r in dict(cost=cost,D=q['D'],predictD=v['D']).items()}
    prob=[p[~first] for p in [q['P'],fit_risk,v['H']]]
    assert (prob[0]>0).all() and (prob[0]<1).all()
    file=root/'peak125/visits105later.npz'
    assert digest(file)==LATER
    y,n=take(file,cells)
    h=idx[~first]
    records=[stats(task,prob,selectors,i[:,h],j[:,h],ref['coverage'][str(age)])
             for age,i,j in zip([108,112,116],y,n,strict=True)]
    ir=intervals(records)
    for tag,m in [('H_P','HP'),('D_P','DP')]:
        np.testing.assert_allclose(ir['tests']['mean_'+tag]['value'],ref['statistics']['tests']['mean_'+m+'_variance']['value'])
    return value(dict(base=ORIGINAL,coefficients=calibrations,rows=[d[2] for d in records],
                      statistics=ir,names=FACES,script=digest(Path(__file__))))


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
