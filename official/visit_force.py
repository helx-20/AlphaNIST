"""Read a prior history, freeze five task fits, then open three later training segments."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from phase_stats import durations
from peak_history import ARCHIVE,BANK,STOP,FIRST,K,BASE,network,digest,PARENT,inputs,read,value,summary
from visit_archive import PINS,READER,chain
from visit_measure import summarize_force,features,predict_all,panel,simultaneous

LATER='05ad6be7e9d52491b97fb785d572f6634aa5af5aed2ed171ddd208499ed2c464'
PLAN='873ac228d6e3871d6ff1280dfcc2f89653d0314a26c400839db1ccd58468788c'


def take(file,cells):
    with np.load(file,allow_pickle=False) as z:
        assert np.array_equal(z['cells'],cells)
        y,t,n=z['code'],z['tick'],z['length']
        assert y.shape==t.shape==n.shape and y.shape[-2:]==(2,K)
        assert np.array_equal(y>=0,(t>=0)&(t<=STOP))
        assert np.array_equal(y>=0,n>0) and np.isin(y,[-1,0,1,2]).all()
        assert (n<=350).all() and (n[y==2]==350).all()
        if y.ndim==3:
            assert np.array_equal(z['sources'],list(PINS.values()))
            assert np.array_equal(z['ages'],[108000,112000,116000])
    return y,n


def signals(rows,truth):
    end=[]
    dense=[]
    slots=[]
    for r in rows:
        n=r['length'].numpy().astype(np.int64)
        z=r['samples'].numpy()
        final=r['final'].numpy()
        assert z.shape==(n.sum(),32) and np.isfinite(z).all() and z.min()>=0
        np.testing.assert_array_equal(final>50,z[:,-1]>50)
        end.append(summarize_force(final,n))
        v=z[:,:-1]
        hit=np.maximum.reduceat(v.max(1),n.cumsum()-n)>50
        # Only success histories can use these two columns. Their endpoint in every action
        # is below threshold, so a run cannot connect across the dropped last substep.
        # Put the measured endpoint back to avoid a false join at the next action start.
        full=durations((z>50).ravel(),32*(n.cumsum()-n),32*n.cumsum())
        dense.append(np.column_stack((summarize_force(v.max(1),n),hit,full>=2)))
        slots.append(r['slots'].numpy())
    u=np.concatenate(slots)
    d=np.concatenate(dense)
    ok=truth['y']==0
    assert np.array_equal(d[ok,-1],truth['run'][ok]) and np.array_equal(d[ok,-2],truth['any'][ok])
    assert len(u)==len(np.unique(u))==245760
    return u,np.concatenate(end),d


def setup(root):
    assert digest(BASE/'VISIT_FORCE_PLAN_CN.md')==PLAN and digest(BASE/'peak_visits.py')==READER
    assert inputs(BASE)['start']==PARENT
    audit=BASE/'peakAudit125formal.json'
    a=json.loads(audit.read_bytes())
    _,y,proof=read(root,'formal',a['version'],a['gpu'])
    assert proof==a and proof['proof']['policy']==PARENT
    path=root/'peak125'/('formal'+a['version']+'.pt')
    rows=torch.load(path,map_location='cpu',weights_only=True,mmap=True)['rows']
    idx,e,d=signals(rows,y)
    p=root/'target20/pool62/shared.pt'
    assert digest(p)==BANK
    cells=torch.load(p,weights_only=True,map_location='cpu')['cells'].numpy()
    task=cells[idx]%5
    assert np.array_equal(task,y['task'])
    _,risk=network(root,100)
    score=torch.load(root/'critical124/risk-128000.pt',weights_only=True,map_location='cpu')['scores'].numpy()[idx]
    assert score.min()>0 and score.max()<=1 and np.isfinite(score).all()
    x=features(score,y['y'],y['n'],e,d)
    old=root/'peak125/visits125span.npz'
    assert digest(old)==ARCHIVE
    code,n=take(old,cells)
    training=(np.arange(len(idx))<FIRST)&(code[:,idx]>=0).all(0)
    models,forecast,scores=predict_all(x,task,score,training,code[:,idx],n[:,idx])
    return idx,cells,models,forecast,scores,dict(prior=ARCHIVE,policy=PARENT,risk=risk,history=digest(audit),
          plan=PLAN,n=training.sum(),training=np.bincount(task[training]),held=len(idx)-FIRST,
          held_tasks=np.bincount(task[FIRST:]),min_risk=score.min(),max_risk=score.max())


def run(root):
    idx,cells,models,pred,scores,audit=setup(root)
    p=root/'peak125/visits105later.npz'
    assert digest(p)==LATER and len(chain(BASE))==3
    y,n=take(p,cells)
    h=idx[FIRST:]
    assert len(h)==40960 and len(np.intersect1d(h,idx[:FIRST]))==0
    task=cells[h]%5
    rec=[]
    q={k:v[FIRST:] for k,v in scores.items()}
    f={k:v[FIRST:] for k,v in pred.items()}
    for a,b in zip(y,n,strict=True):
        code,span=a[:,h],b[:,h]
        eligible=(code>=0).all(0)
        obj=panel(task,f,q,code,span)
        for k,m in obj[2]['methods'].items():
            other=summary(task[eligible],q[k][eligible],code[:,eligible],span[:,eligible])
            np.testing.assert_allclose([other[i] for i in ('drawn','per_step','ratio','target','max_w','cost')],
                       [m['draw']*1.e-4,m['per_step']*1.e-6,m['ratio'],m['mean'],m['maximum_weight'],m['cost']],
                       atol=1.e-13,rtol=1.e-10)
        rec.append(obj)
    return value(dict(audit=audit,sources=PINS,later=LATER,models=models,
                      coverage={k:r[2] for k,r in zip([108,112,116],rec,strict=True)},
                      statistics=simultaneous(rec),
                      scripts={f:digest(BASE/f) for f in ['visit_archive.py','visit_force.py','visit_measure.py']}))


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
