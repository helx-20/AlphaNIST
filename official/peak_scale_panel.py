"""Compare selected native MR91 against its 0.6 copy and the earlier 0.6 MR88 model."""
from pathlib import Path
import sys,json
import torch
import numpy as np

from dense_scale_panel import reference,START,GRID,PREV,read,old
import dense_scale as earlier
import peak_scale as spec
from peak_scale import CARDS,SEEDS,BANKS,digest
from fixed_five import verify,STAMP,TASKS
from five_development import audit,five_log,summary
from global_suite import lanes
from long_panel import indicators
from replica_metric import check_slots
from renew_report import pair

NATIVE='w92stayback91'
SMALL='p103stayback91'
PREVIOUS='u97backmild88'
CELLS={PREVIOUS:'backmild',**spec.CELLS}
assert list(CELLS)==[PREVIOUS,SMALL]


def transfer(a,b):
    def code(p):
        y=p['safety'].astype(int)+2*p['timeout'].astype(int)
        assert np.array_equal(y==0,p['clean']) and np.isin(y,[0,1,2]).all()
        return y
    z=3*code(a)+code(b)
    matrix=np.stack([np.bincount(v.ravel(),minlength=9).reshape(3,3) for v in z.transpose(1,0,2)])
    for i,k in enumerate(('clean','safety','timeout')):
        np.testing.assert_array_equal(matrix.sum(2)[:,i],a[k].sum((0,2)))
        np.testing.assert_array_equal(matrix.sum(1)[:,i],b[k].sum((0,2)))
    return matrix.tolist()


def inspect(root,kind,include=False):
    assert kind=='peak'
    cells=list(CELLS)
    model,h,prev,initial=reference(root)
    files={old.FILE.name:GRID,'noiseGrid78full.json':PREV}
    def table(name):
        f=Path(name)
        files[name]=digest(f)
        data=read(f,files[name])
        verify(data)
        return data
    ref88=table('denseScaleCheck97all.json')
    banks=[(earlier,table('returnPoint88.json'),ref88),
           (spec,table('hundredPoint91.json'),None)]
    for mod,native,ref in banks:
        for k in ('sha','log','age'):
            assert initial[k]==native['training']['s84plain84'][k]
    paths={START:(model,h,GRID)}
    for k in cells:
        (module,native,_),=[b for b in banks if k in b[0].CELLS]
        f=module.metadata(k)
        m=CELLS[k]
        files[f.name]=digest(f)
        a=read(f,files[f.name])
        assert a==module.make(root,m,False)
        n=a['models'][k]
        assert n['source']==native['totals'][n['name']]['sha']
        assert a['train']==native['training'][n['name']]
        assert n['multiplier']==.6 and n['gpu']==CARDS
        paths[k]=(module.endpoint(root,k),n['sha'],files[f.name])
    native=banks[-1][1]
    assert native['at']==91000 and cells[-1]==SMALL
    path,train=spec.original.source(root,NATIVE)
    assert train==native['training'][NATIVE] and train['sha']==a['models'][SMALL]['source']
    paths[NATIVE]=(path,train['sha'],train['log'])
    names=list(paths)
    assert len(set(u[1] for u in paths.values()))==len(names)
    records=[]
    slot=[]
    pieces={n:[] for n in names}
    for i,(s,sha) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert s==SEEDS[i] and digest(folder/'bank.pt')==sha
        rec,raw,ix=audit(folder,s,{n:(n,f[0]) for n,f in paths.items()})
        logs={}
        for n,(p,h,t) in paths.items():
            row=rec['models'][n]
            assert row['sha']==h
            logs[n]=five_log('original',n,s,row,p,t,folder)
            assert logs[n]['gpu']==CARDS[i]
            pieces[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        r=prev['records'][i]
        assert all(rec[k]==r[k]==native['records'][i][k] for k in ('seed','bank','initial','slots'))
        assert rec['models'][START]==r['models'][START] and logs[START]==r['logs'][START]
        records.append(dict(**rec,logs=logs))
        slot.append(ix)
    check_slots(np.stack(slot))
    report=dict(order=names,files=files,scale=.6,native_model=NATIVE,slots=37530,trials=102400,tasks=list(TASKS),
                records=records,manifest=STAMP,totals=summary(records,names))
    verify(report)
    assert report['totals'][START]==prev['totals'][START]
    for module,_,ref in banks[:1]:
        for k in [START,*[j for j in cells if j in module.CELLS]]:
            assert report['totals'][k]==ref['totals'][k]
            for a,b in zip(report['records'],ref['records'],strict=True):
                assert a['models'][k]==b['models'][k] and a['logs'][k]==b['logs'][k]
    assert report['totals'][NATIVE]==native['totals'][NATIVE]
    assert report['totals'][NATIVE]['success']==101562 and report['totals'][PREVIOUS]['success']==101950
    for a,b in zip(report['records'],native['records'],strict=True):
        assert a['models'][NATIVE]==b['models'][NATIVE] and a['logs'][NATIVE]==b['logs'][NATIVE]
    panel={n:indicators(*np.stack(v,axis=1)) for n,v in pieces.items()}
    for n,p in panel.items():
        for k,m in zip(('clean','safety','timeout'),('by_task','safety','timeout'),strict=True):
            assert p[k].sum((0,2)).tolist()==report['totals'][n][m]
    report['comparisons']={a+'_'+b:pair(panel[a],panel[b]) for i,a in enumerate(names) for b in names[:i]}
    report['factors']={k:1. if k==NATIVE else .6 for k in names}
    report['transitions']={k:transfer(panel[k],panel[SMALL]) for k in (NATIVE,PREVIOUS)}
    return (report,panel,np.stack(slot)) if include else report


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(inspect(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))
