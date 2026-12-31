"""Contrast the active initial-state proposals on identical starts, one rollout stream at a time."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import torch

WIDTH,TICKS,SIZE=4096,256000,262144
ROWS=('failed','safety','timeout')
TAGS={'W':'wpick','R':'mixed'}
VERSIONS=('W','R','parent','target')
DIFFS=(('W','R'),('W','parent'),('R','parent'),('W','target'),('R','target'))


def digest(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        while b:=f.read(1048576):h.update(b)
        return h.hexdigest()


def sample(root,code,k,bank):
    from state_risk import load
    from target_training import fingerprint
    seed=k-4
    method=TAGS[code]
    stem=f'{method.capitalize()}GrowplainS{seed}U2000'
    receipt=Path(stem+'.json')
    doc=json.loads(receipt.read_bytes())
    assert doc['stem']==stem and doc['method']==method and doc['age']==(k+2)*1000
    assert doc['bank']==bank and not doc['entropy_off'] and not doc['solver_faults']
    assert doc['updates']==doc['entropy_on']==2000
    assert doc['total']['steps']==2*WIDTH*TICKS and doc['total']['selected']==524288000
    start=doc['reference']
    prior=None
    if k>84:
        prior=Path(f'{method.capitalize()}GrowplainS{seed-2}U2000.json')
        r=json.loads(prior.read_bytes())
        assert r['age']==k*1000 and doc['parent']==r['model']['sha']
        entry,=r['refresh']
        assert start['risk']==entry['sha'] and start['model']==entry['fit']['current']
    path=root/'target20'/'search'/stem
    combined=None
    for j,row in enumerate(doc['ranks']):
        assert row['seed']==seed+j and j in (0,1)
        f=path/f'control-{seed+j}.pt'
        assert digest(f)==row['hashes'][f.name]
        d=load(f)
        assert d['mode']=='control' and d['seed']==seed+j and d['ticks']==TICKS and d['bank']==bank
        b=d['draw_summary']
        tab=d['slots']
        assert b['after']==[TICKS] and b['reset_offset']==[b['total']] and b['tick']==TICKS
        assert b['per_version'].shape==b['versions'].shape==(2,SIZE) and not b['per_version'][1].any()
        assert not d['support_changes'] and d['proposal']['risk']==start['risk']
        assert tab['fields'][:4]==['steps','completed','failed','safety']
        assert not tab['counts'][[0,2]].any()
        cells=tab['cells']
        t=cells%5
        p=.2/torch.bincount(t)[t].double()
        q=b['versions'][0]
        assert q.shape==p.shape==(SIZE,) and torch.isfinite(q).all()
        assert abs(q.sum()-1)<1e-12 and q.min()>=.5/SIZE and fingerprint([p,q])==start['table']
        assert fingerprint([(p/q).float()])==start['ratio']
        assert np.allclose(np.bincount(t.numpy(),weights=q.numpy()),start['q'],rtol=0,atol=1e-11)
        if j:
            for a,h in zip((cells,p,q),saved,strict=True):assert torch.equal(a,h)
        else:saved=[v.clone() for v in (cells,p,q)]
        exposure=b['per_version'][0].numpy().astype(np.int64)
        steps,done,fail,safe=tab['counts'][1,:,:4].numpy().astype(np.int64).T
        assert steps.sum()==WIDTH*TICKS and np.all((0<=safe)&(safe<=fail)&(fail<=done)&(done<=exposure))
        assert exposure.sum()==b['total']==done.sum()+WIDTH
        resets=b['resets'].numpy()
        assert resets.shape==(b['total'],2) and resets[-1,0]//WIDTH==TICKS
        assert np.array_equal(np.bincount(resets[:,1],minlength=SIZE),exposure)
        last=resets[:,0]//WIDTH==TICKS
        unplayed=np.bincount(resets[last,1],minlength=SIZE)
        assert np.all(unplayed<=exposure-done)
        v=np.stack([exposure,unplayed,done,fail,safe,fail-safe])
        combined=v.copy() if combined is None else combined+v
        del d,tab,b,resets
    assert j==1
    for a,val in zip(('completed','failed','safety','timeout'),combined[2:],strict=True):
        assert int(val.sum())==doc['total'][a]
    inputs={receipt.name:digest(receipt)}
    if prior is not None:inputs[prior.name]=digest(prior)
    return tuple(z.numpy() for z in saved),combined,inputs


def bounds(coef,yes,later,n):
    """Exact lower and upper over binary completions for this one linear functional."""
    z=coef@yes/n
    return [float(z),float(z+np.minimum(coef,0.)@later/n),float(z+np.maximum(coef,0.)@later/n)]


def table(task,p,q,code,counts):
    draw,unused,done,*outcomes=counts
    n=int(draw.sum())
    later=draw-done
    assert np.all(unused<=later) and np.all(later>=0)
    assert len(q)==4 and all(np.all(v>0) and abs(v.sum()-1.)<1.e-10 for v in q.values())
    law=q[code]
    ratios={k:v/law for k,v in q.items()}
    coef={k:p*p/(v*law) for k,v in q.items()}
    np.testing.assert_allclose(coef['target'],ratios['target'],rtol=1.e-13,atol=0)
    np.testing.assert_array_equal(q['target'],p)
    rows={}
    for label,y in zip(ROWS,outcomes,strict=True):
        def one(d):
            scores={k:bounds(v,y,later,n) for k,v in d.items()}
            diffs={a+'_'+b:bounds(d[a]-d[b],y,later,n) for a,b in DIFFS}
            for a,b in DIFFS:
                assert abs(diffs[a+'_'+b][0]-scores[a][0]+scores[b][0])<1.e-12
            return dict(scores=scores,diffs=diffs)
        raw=one(ratios)
        second=one(coef)
        assert abs(raw['scores'][code][0]-y.sum()/n)<1.e-14
        taskraw=np.bincount(task,weights=(ratios['W']-ratios['R'])*y,minlength=5)/n
        tasksq=np.bincount(task,weights=(coef['W']-coef['R'])*y,minlength=5)/n
        assert abs(taskraw.sum()-raw['diffs']['W_R'][0])<1.e-12
        assert abs(tasksq.sum()-second['diffs']['W_R'][0])<1.e-12
        rows[label]=dict(raw=raw,second=second,task_raw=taskraw.tolist(),task_second=tasksq.tolist(),count=int(y.sum()))
    for k in ('raw','second'):
        for m in q:
            x=[r[k]['scores'][m][0] for r in rows.values()]
            assert abs(x[0]-x[1]-x[2])<1.e-11
    return dict(starts=n,done=int(done.sum()),unused=int(unused.sum()),later=int(later.sum()),
                check_mass={k:float(x@draw/n) for k,x in ratios.items()},rows=rows)


def compare(p,task,q,results):
    common={m:dict(mass=np.bincount(task,weights=x,minlength=5).tolist(),ess=float(1/(p*p/x).sum()),
                   max_ratio=float((p/x).max())) for m,x in q.items()}
    tv={a+'_'+b:float(np.abs(q[a]-q[b]).sum()/2) for a,b in DIFFS}
    streams={c:table(task,p,q,c,r) for c,r in results.items()}
    diff={}
    for label in ROWS:
        left,right=[streams[c]['rows'][label]['raw']['scores'] for c in ('W','R')]
        delta=left['W'][0]-right['R'][0]
        start=.5*(left['W'][0]-left['R'][0]+right['W'][0]-right['R'][0])
        rest=.5*(left['W'][0]+left['R'][0]-right['W'][0]-right['R'][0])
        assert abs(delta-start-rest)<1.e-12
        diff[label]=dict(delta=delta,table=start,elsewhere=rest)
    return dict(proposals=common,tv=tv,streams=streams,change=diff)


def run(root,k):
    assert k in (84,86,88,90)
    bank='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
    d={}
    results={}
    files={}
    cells=None
    for t in TAGS:
        (x,p,q),r,entry=sample(root,t,k,bank)
        if cells is None:cells=x
        else:np.testing.assert_array_equal(cells,x)
        d[t]=q
        results[t]=r
        files.update(entry)
    if k==84:
        np.testing.assert_array_equal(d['W'],d['R'])
        d['parent']=d['W']
    else:
        (c,b,d['parent']),_,parent=sample(root,'W',84,bank)
        np.testing.assert_array_equal(c,cells)
        np.testing.assert_array_equal(b,p)
        files.update(parent)
    d['target']=p
    return dict(**compare(p,cells%5,d,results),start=k,files=files,program=digest(Path(__file__)))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
