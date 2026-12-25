"""Pair all outcomes with the zero-scale trajectory and account for every success flip."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from fixed_five import verify,TASKS
from global_suite import lanes
from noise_grid import GRID,NAMES,key
from noise_grid_report import collect
from state_risk import digest


def outcome(y,t):
    assert y.shape==t.shape and np.isin(y,[0,1,2]).all()
    assert np.all((1<=t)&(t<=375)) and np.all(t[y==2]==375)


def median(t,mask):
    return float(np.median(t[mask])) if mask.any() else None


def flow(a,b,t):
    """Rows are zero-noise outcomes and columns are evaluated outcomes in the same order."""
    assert a.shape==b.shape==t.shape and np.isin(a,[0,1,2]).all()
    outcome(b,t)
    cells=np.bincount((a*3+b).ravel().astype(int),minlength=9).reshape(3,3)
    wins=int(cells[1:,0].sum())
    losses=int(cells[0,1:].sum())
    delta=wins-losses
    assert delta==int((b==0).sum())-int((a==0).sum())
    at_risk=a==2
    won=at_risk&(b==0)
    counted={str(k):int((won&(t<=k)).sum()) for k in (50,100,150,200,250,300,350,375)}
    assert counted['375']==cells[2,0]
    return dict(matrix=cells.tolist(),wins=wins,losses=losses,net=delta,
                prior_timeout=dict(n=int(at_risk.sum()),by=counted,median=median(t,won),
                                   other_median=median(t,(~at_risk)&(b==0))))


def both(root,stage):
    levels={'zero':(0,5),'anchor':(0,3,5),'full':GRID}[stage]
    p=Path('noiseGrid78'+stage+'.json')
    info=json.loads(p.read_bytes())
    verify(info)
    d,data,slots=collect(root,levels)
    assert all(info[k]==v for k,v in d.items())
    outputs={}
    for m in NAMES:
        zero=data[key(m,0)]
        a=zero['safety'].astype(int)+2*zero['timeout']
        assert np.array_equal(a==0,zero['clean'])
        for i in levels:
            k=key(m,i)
            paths=[]
            for j,r in enumerate(d['records']):
                folder=root/'fiveBanks'/str(r['seed'])
                paths.append(lanes(folder/(k+'.json'),r['models'][k],data[k]['clean'][j]))
            b,t=np.stack(paths,axis=1)
            assert a.shape==b.shape==slots.shape==(5,5,4096)
            out=flow(a,b,t)
            tasks=[flow(a[:,j],b[:,j],t[:,j]) for j in range(5)]
            banks=[flow(a[j],b[j],t[j]) for j in range(5)]
            for rows in (tasks,banks):
                assert np.sum([r['matrix'] for r in rows],axis=0).tolist()==out['matrix']
                assert sum(r['net'] for r in rows)==out['net']
            for j,r in enumerate(tasks):
                w=np.asarray(r['matrix'])
                for f,axis in [(key(m,0),1),(k,0)]:
                    z=d['totals'][f]
                    assert w.sum(axis).tolist()==[z[kind][j] for kind in ('by_task','safety','timeout')]
            assert out['net']==d['totals'][k]['success']-d['totals'][key(m,0)]['success']
            if stage=='full' and i>0:
                z=info['contrasts'][f'{m}0_{i}']['clean']
                assert (z['wins'],z['losses'],z['net'])==(out['losses'],out['wins'],-out['net'])
            outputs[k]=dict(total=out,tasks=tasks,banks=banks)
    return dict(source=digest(p),levels=list(levels),tasks=list(TASKS),
                order=['success','safety','timeout'],paired=outputs)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(both(Path(sys.argv[1]),sys.argv[2]),allow_nan=False,indent=2))
