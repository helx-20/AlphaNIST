"""Compare reset traffic with simulator steps before and after importance correction."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from fixed_five import TASKS
from state_risk import digest,load


METHODS={9:['ordinary','bandtotal'],10:['jointcost','jointsoft','jointfail','bytask'],
         12:['latehazard'],17:['weaklong'],18:['bandlong'],21:['bandlight','bandheavy'],
         22:['nested','halftask'],23:['tasklight','taskheavy'],
         24:['bandstrata','taskstrata'],28:['latetask','lateband']}
FIELDS=('starts','steps','done','failures','safety','weighted_starts','weighted_steps')
ROWS=['end','lane','slot','length','result','ratio_bits','ticket']


def audit(rows,laws,boundaries,tasks,raw,draws):
    assert rows.dtype==np.int32 and rows.ndim==2 and rows.shape[1]==7
    assert np.array_equal(np.unique(tasks),np.arange(5)) and tasks.ndim==1
    assert laws.shape==(len(boundaries),len(tasks)) and (laws>0).all()
    assert boundaries[0]==0 and (np.diff(boundaries)>0).all()
    np.testing.assert_allclose(laws.sum(1),1.,rtol=0,atol=1.e-12)
    p=.2/np.bincount(tasks)[tasks]
    np.testing.assert_allclose(laws[0],p,rtol=0,atol=1.e-15)
    end,_,slot,length,result,bits,ticket=rows.T
    assert ((slot>=0)&(slot<len(tasks))&(end>=length)&(length>=0)&(length<=350)).all()
    assert np.isin(result,range(4)).all()
    assert (ticket>=0).all() and ticket.max()==len(ticket)-1 and (np.bincount(ticket)==1).all()
    version=np.searchsorted(boundaries,end-length,side='right')-1
    w=bits.view(np.float32)
    assert np.array_equal(w,(laws[0]/laws).astype(np.float32)[version,slot])
    assert np.array_equal(np.bincount(slot,minlength=len(tasks)),draws)
    for j,x in enumerate((length,result!=0,result>=2,result==3)):
        assert np.array_equal(np.bincount(slot,weights=x,minlength=len(tasks)),raw[:,j])
    ix=tasks[slot]
    totals=np.stack([np.bincount(tasks,weights=v,minlength=5) for v in (draws,*raw[:,:4].T)])
    weighted=np.stack([np.bincount(ix,weights=x,minlength=5) for x in (w,w.astype(float)*length)])
    return np.vstack((totals,weighted))


def worker(folder,seed,name,d):
    path=folder/f'control-{seed}.pt'
    assert digest(path)==d['record'] and digest(folder/f'catalog-{seed}.pt')==d['bank']
    b=load(path)
    assert b['bank']==d['bank'] and b['seed']==seed and b['ticks']==32000
    assert b['initial']==d['initial'] and b['material']==d['material']
    v=b['slots']
    assert not v['counts'][[0,2]].any()
    assert v['fields'][:4]==['steps','completed','failed','safety']
    tasks=v['cells'].long().numpy()%5
    s=b['draw_summary']
    raw=v['counts'][1].numpy()
    draws=b['draws'].numpy()
    assert draws.sum()==s['total']==d['draws']==raw[:,1].sum()+4096
    assert raw[:,0].sum()==4096*32000
    if name=='ordinary':
        assert torch.equal(b['p'],b['q'])
        np.testing.assert_allclose(b['p'].numpy(),.2/np.bincount(tasks)[tasks],rtol=0,atol=1.e-15)
        a=np.stack([np.bincount(tasks,weights=x,minlength=5) for x in (draws,*raw[:,:4].T)])
        return np.vstack((a,a[:2]))
    assert s['fields']==ROWS and s['proposal']==name and len(s['boundaries'])==20
    t=audit(s['rows'].numpy(),s['laws'].numpy(),s['boundaries'],tasks,raw,draws)
    h=d['history']
    assert [v['first'] for v in h]==s['boundaries']
    for i,field in [(0,'draws'),(5,'weighted_draws'),(6,'weighted_steps')]:
        if field in h[0]:
            np.testing.assert_allclose(t[i],np.sum([k[field] for k in h],axis=0),rtol=1.e-10)
    return t


def run(root,cut):
    assert cut in (21,23,24,28)
    methods={}
    for wave,names in METHODS.items():
        if wave>cut:
            continue
        for name in names:
            stem='Search'+name.capitalize()+'S66U1000'
            p=Path(stem+'.json')
            d=json.loads(p.read_bytes())
            assert d['log']==digest(p.with_suffix('.log')) and d['name']==name and d['arm']=='control'
            assert not d['solver_faults'] and d['entropy']==0 and d['updates']==1000
            assert [r['seed'] for r in d['ranks']]==[66,67]
            u=sum(worker(root/'target20/search'/stem,r['seed'],name,r) for r in d['ranks'])
            sums=dict(zip(FIELDS,u.sum(1),strict=True))
            for k,field in [('steps','steps'),('done','done'),('failures','failed'),('safety','safety')]:
                assert sums[k]==d['total'][field]
            if name!='ordinary':
                assert np.array_equal(u[1:5].T,d['by_task'])
            assert sums['starts']==sums['done']+8192 and sums['steps']==262144000
            methods[name]=dict(wave=wave,training=digest(p),model=d['model']['sha'],log=d['log'],
                               counts={k:(x if k.startswith('weighted') else x.astype(int)).tolist()
                                       for k,x in zip(FIELDS,u,strict=True)},
                               fractions={k:(x/x.sum()).tolist() for k,x in zip(FIELDS,u,strict=True)})
    return dict(cut=cut,tasks=list(TASKS),rows=methods)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
