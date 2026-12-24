"""Use the stored v10 full pre-action census. Missing paired rollouts never receive labels."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from freeze_report import sha
from sibling_residual import iterate,BASE
from fork_calibrate import fit,predict,partitions,GAIN,STEP
from fork_price import top,curve
from cycle_rule import REF,POP,MAX

FIRST='975499eb15cc9e24f9d24ce6fa627139e3e86410be236c546765cdb825a14cbe'
NAMES=('ratio','raw','calibrated','cal_ratio','reference_change')
TOL=1.e-9


def group(i,j,x,record):
    p=record['panel']
    live=p['order'][2*REF:]
    alive=live[p['active'][live]].numpy()
    assert len(alive)>=MAX
    forecast=p['y'][alive].double().numpy()
    gain=forecast[:,0]*p['origin'][alive].double().numpy()**2
    prediction=np.column_stack((gain,forecast[:,1]))
    # 'ratio' is the original ranking, including the denominator floor.
    ratio=gain/np.maximum(forecast[:,1],8.)
    np.testing.assert_allclose(ratio,p['score'][alive].numpy(),rtol=2.e-12,atol=0.)
    label=x[:,0].astype(np.int64)
    positions=np.full(4096,-1,int)
    positions[alive]=np.arange(len(alive))
    ids=positions[label]
    assert np.all(ids>=0) and len(np.unique(ids))==len(ids)
    orig=top(ratio,MAX)
    np.testing.assert_array_equal(np.sort(alive[orig]),x[x[:,9]==1,0])
    np.testing.assert_allclose(prediction[ids,0],x[:,3]**2*x[:,12])
    np.testing.assert_allclose(prediction[ids,1],x[:,13])
    y=np.column_stack((x[:,6],x[:,4:6].mean(1)))
    return dict(i=i,rank=j,fold=int(partitions(i)),labels=ids,actual=y,p=prediction,ratio=orig)


def describe(pred,fix,y):
    assert len(y)>0 and y.shape==pred.shape==fix.shape
    return dict(n=len(y),before=pred.mean(0).tolist(),after=fix.mean(0).tolist(),
                observed=y.mean(0).tolist(),negative=int((y[:,0]<0).sum()),
                before_mae=np.abs(pred-y).mean(0).tolist(),after_mae=np.abs(fix-y).mean(0).tolist())


def calibrate(groups):
    p=np.concatenate([g['p'][g['labels']] for g in groups])
    y=np.concatenate([g['actual'] for g in groups])
    b=np.concatenate([np.full(len(g['labels']),g['fold']) for g in groups])
    a=np.concatenate([np.isin(g['labels'],g['ratio']) for g in groups])
    assert len(p)==9857 and a.sum()==3072
    scales=[fit(p[b!=f],y[b!=f]) for f in range(4)]
    for g in groups:
        g['pred'],g['support']=predict(g['p'],scales[g['fold']])
    q=np.concatenate([g['pred'][g['labels']] for g in groups])
    stats={}
    for label,sel in [('all',np.ones(len(a),bool)),('old',a)]:
        stats[label]=describe(p[sel],q[sel],y[sel])
        for idx,cuts in enumerate((GAIN,STEP)):
            bands=np.searchsorted(cuts,p[:,idx],side='right')
            stats[label][('gain','duration')[idx]]=[describe(p[u],q[u],y[u]) if (u:=sel&(bands==i)).any()
                                                    else None for i in range(len(cuts)+1)]
    return dict(folds=scales,combined=fit(p,y),labels=stats,step=STEP.tolist(),gain=GAIN.tolist())


def summarize(groups,c,v,reference):
    price=v/c
    for g in groups:
        a,b=g['p'].T
        y,x=g['pred'].T
        g['ix']=[g['ratio'],top(a-price*b,MAX),top(y-price*x,MAX),
                 top(y/np.maximum(x,8.),MAX),top(y-reference*x,MAX)]
    sets={}
    for name,idx in zip(NAMES,range(len(NAMES)),strict=True):
        q=[g['ix'][idx] for g in groups]
        vs=np.concatenate([g['p'][i] for g,i in zip(groups,q,strict=True)])
        cal=np.concatenate([g['pred'][i] for g,i in zip(groups,q,strict=True)])
        hits=np.concatenate([g['support'][i] for g,i in zip(groups,q,strict=True)])
        overlap={key:int(sum(np.isin(i,g['ix'][k]).sum() for g,i in zip(groups,q,strict=True)))
                 for k,key in enumerate(NAMES)}
        present=int(sum(np.isin(i,g['labels']).sum() for g,i in zip(groups,q,strict=True)))
        sets[name]=dict(n=len(vs),available=present,overlap=overlap,raw=vs.sum(0).tolist(),
                        estimated=cal.sum(0).tolist(),zero=int((hits==0).sum()),thin=int((hits<32).sum()),
                        limit=sum(len(i)==MAX for i in q))
    assert sets['ratio']['available']==sets['ratio']['n']==MAX*len(groups)
    bounds={}
    for col in ('p','pred'):
        scale=len(groups)*POP
        pools=[(g[col][:,1]/(scale*c),g[col][:,0]/(scale*v)) for g in groups]
        bounds[col]=curve(pools,MAX)
        d=sets['raw' if col=='p' else 'calibrated']
        G,D=d['raw' if col=='p' else 'estimated']
        assert abs((1+D/(c*scale))*(1-G/(v*scale))-bounds[col]['fixed'])<TOL
    return dict(groups=len(groups),eligible=sum(len(g['p']) for g in groups),lists=sets,bounds=bounds)


def run(jobs,proof,centers,first):
    assert sha(first)==FIRST and sha(proof)==BASE
    c,v=json.loads(first.read_bytes())['statistics']['averages'][-1][:2]
    c2,v2=json.loads(proof.read_bytes())['statistics']['averages'][-1][:2]
    groups=[group(*z) for z in iterate(jobs,proof,centers)]
    assert len(groups)==128
    evidence=calibrate(groups)
    blocks={str((i+1)*32):summarize([g for g in groups if g['i']%4==i],c,v,v2/c2) for i in range(4)}
    blocks['all']=summarize(groups,c,v,v2/c2)
    return dict(first=FIRST,base=BASE,cap=MAX,c=c,v=v,ratio=v/c,second=v2/c2,
                partitions=evidence,table=blocks)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:])),allow_nan=False,indent=2,sort_keys=True))
