"""At 92k, isolate the training table with / without restart on the same evaluation GPU."""
from pathlib import Path
import sys,json
import torch
import numpy as np
import force_scale as spec
from force_scale import CARDS,SEEDS,BANKS,digest
from force_panel import detail,counts,transfers,ENDS,at,report
from force_stats import draw_by_task,SEED
from probe_stats import intervals
from fixed_five import verify,STAMP,TASKS
from five_development import audit,five_log,summary
from global_suite import lanes
from long_panel import indicators
from replica_metric import check_slots
from renew_report import pair

CODES=('M','MR','C','CR')
NAMES=tuple(spec.CELLS)
PAIRS=(('M','C'),('MR','CR'))
assert len(NAMES)==len(CODES)


def compare(cells,slots,reps=5000):
    """Positive effects mean additional successes or fewer contact-force failures."""
    assert tuple(cells)==CODES and slots.shape[:2]==(5,5)
    for a in cells.values():
        assert a.shape==slots.shape and np.isin(a,np.arange(6)).all()
    delta={}
    for u,v in PAIRS:
        a,b=cells[u],cells[v]
        tag=v+'_'+u
        delta[tag+'_success']=(b==0).astype(int)-(a==0)
        delta[tag+'_force_removed']=np.isin(a,[1,2,3]).astype(int)-np.isin(b,[1,2,3])
    data=np.stack(list(delta.values()),axis=-1)
    point={k:float(x.mean()*100) for k,x in delta.items()}
    draws=dict(zip(delta,draw_by_task(data,slots,reps).mean(0).T,strict=True))
    return dict(draws=reps,seed=SEED,**intervals(point,draws,tuple(delta)))


def inspect(root):
    files={}
    def table(name):
        files[name]=digest(Path(name))
        d=report(name)
        verify(d)
        return d
    previous=table('twinScaleCheck97.json')
    assert files['twinScaleCheck97.json']==spec.PREVIOUS
    native=table('forcePoint92.json')
    paths={}
    for code,k in zip(CODES,NAMES,strict=True):
        m=spec.CELLS[k]
        f=spec.metadata(k)
        files[f.name]=digest(f)
        a=json.loads(f.read_bytes())
        assert a==spec.make(root,m,False)
        n=a['models'][k]
        assert n['name']==at(92,code)[0] and n['source']==native['totals'][n['name']]['sha']
        assert a['train']==native['training'][n['name']]
        assert n['multiplier']==.6 and n['gpu']==[1]*5
        paths[k]=(spec.endpoint(root,k),n['sha'],files[f.name])
        if m in spec.CONTROLS:
            old=spec.prior(k)
            assert n['sha']==previous['totals'][old]['sha']
            meta=spec.old.metadata(old)
            files[meta.name]=digest(meta)
            assert files[meta.name]==previous['files'][meta.name]
            paths[old]=(spec.old.endpoint(root,old),n['sha'],files[meta.name])
    records=[]
    slot=[]
    pieces={n:[] for n in NAMES}
    sub={m:[] for m in CODES}
    for i,(s,sha) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert s==SEEDS[i] and digest(folder/'bank.pt')==sha
        stems={k:spec.evaluation(k,s) for k in NAMES}
        rec,raw,ix=audit(folder,s,{k:(n,paths[n][0]) for k,n in stems.items()})
        logs={}
        prev=previous['records'][i]
        for m,k in zip(CODES,NAMES,strict=True):
            n=stems[k]
            p,h,t=paths[n]
            row=rec['models'][k]
            assert row['sha']==h
            logs[k]=five_log('original',n,s,row,p,t,folder)
            assert logs[k]['gpu']==1
            if n!=k:
                assert row==prev['models'][n] and logs[k]==prev['logs'][n] and CARDS[i]==1
            path=folder/(n+'.json')
            pieces[k].append(lanes(path,row,raw[k]))
            sub[m].append(detail(path,row,pieces[k][-1])[0])
        assert all(rec[k]==prev[k]==native['records'][i][k] for k in ('seed','bank','initial','slots'))
        records.append(dict(**rec,logs=logs,files=stems))
        slot.append(ix)
    slots=np.stack(slot)
    check_slots(slots)
    d=dict(order=NAMES,codes=CODES,files=files,scale=.6,at=92000,slots=37530,trials=102400,tasks=list(TASKS),
           records=records,manifest=STAMP,totals=summary(records,NAMES))
    verify(d)
    panel={m:indicators(*np.stack(pieces[n],axis=1)) for m,n in zip(CODES,NAMES,strict=True)}
    cells={m:np.stack(v) for m,v in sub.items()}
    reasons={m:counts(x).tolist() for m,x in cells.items()}
    for m,n in zip(CODES,NAMES,strict=True):
        x=cells[m]
        for k,f,y in [('clean','by_task',x==0),('safety','safety',(x>=1)&(x<=4)),('timeout','timeout',x==5)]:
            np.testing.assert_array_equal(panel[m][k],y)
            assert y.sum((0,2)).tolist()==d['totals'][n][f]
    cross={}
    for u,v in PAIRS:
        z=transfers(cells[u],cells[v])
        np.testing.assert_array_equal(np.sum(z,2).T,reasons[u])
        np.testing.assert_array_equal(np.sum(z,1).T,reasons[v])
        cross[u+'_to_'+v]=z
    d['reasons']=dict(order=ENDS,counts=reasons,transfers=cross)
    d['comparisons']={v+'_'+u:pair(panel[v],panel[u]) for u,v in PAIRS}
    d['secondary']=compare(cells,slots)
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(inspect(Path(sys.argv[1])),indent=2,allow_nan=False))
