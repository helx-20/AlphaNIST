"""Same held-out inputs and 0.6 scaling at the common 100k endpoint."""
from pathlib import Path
import sys,json
import torch
import numpy as np

from dense_scale_panel import reference,START,GRID,PREV,read,old
import hundred_scale as control
import far_scale as spec
from far_stats import analyze,outcomes,CODES
from seven_scale import CARDS,SEEDS,BANKS,digest
from fixed_five import verify,STAMP,TASKS
from five_development import audit,five_log,summary
from global_suite import lanes
from long_panel import indicators
from replica_metric import check_slots
from renew_report import pair

CELLS=spec.CELLS
assert len(CELLS)==5 and tuple(CELLS.values())==spec.ARMS


def inspect(root,kind,include=False):
    assert kind=='far'
    cells=list(CELLS)
    model,h,prev,initial=reference(root)
    files={old.FILE.name:GRID,'noiseGrid78full.json':PREV}
    def table(name):
        f=Path(name)
        files[name]=digest(f)
        data=read(f,files[name])
        verify(data)
        return data
    ref100=table('hundredScaleCheck103.json')
    control_native=table('hundredPoint100.json')
    new=table('farPoint100.json')
    for native in (control_native,new):
        for k in ('sha','log','age'):
            assert initial[k]==native['training']['s84plain84'][k]
    paths={START:(model,h,GRID)}
    for k,m in CELLS.items():
        native=control_native if m in spec.CONTROLS else new
        f=spec.metadata(k)
        files[f.name]=digest(f)
        a=read(f,files[f.name])
        assert a==spec.make(root,m,False)
        n=a['models'][k]
        assert n['name']==spec.label(m) and n['source']==native['totals'][n['name']]['sha']
        assert a['train']==native['training'][n['name']]
        assert n['multiplier']==.6 and n['gpu']==[1]*5
        paths[k]=(spec.endpoint(root,k),n['sha'],files[f.name])
    names=[START,*cells]
    for k,m in CELLS.items():
        if m in spec.CONTROLS:
            prior=spec.prior(k)
            meta=control.metadata(prior)
            files[meta.name]=digest(meta)
            assert files[meta.name]==ref100['files'][meta.name]
            assert paths[k][1]==ref100['totals'][prior]['sha']
            paths[prior]=(control.endpoint(root,prior),paths[k][1],files[meta.name])
    assert len(set(u[1] for u in paths.values()))==len(names)
    records=[]
    slot=[]
    pieces={n:[] for n in names}
    for i,(s,sha) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert s==SEEDS[i] and digest(folder/'bank.pt')==sha
        stems={START:START,**{k:spec.evaluation(k,s) for k in cells}}
        rec,raw,ix=audit(folder,s,{k:(n,paths[n][0]) for k,n in stems.items()})
        logs={}
        r=prev['records'][i]
        t=ref100['records'][i]
        for k,n in stems.items():
            p,h,sig=paths[n]
            row=rec['models'][k]
            assert row['sha']==h
            logs[k]=five_log('original',n,s,row,p,sig,folder)
            assert logs[k]['gpu']==(CARDS[i] if k==START else 1)
            pieces[k].append(lanes(folder/(n+'.json'),row,raw[k]))
            if k!=n:
                assert row==t['models'][n] and logs[k]==t['logs'][n] and CARDS[i]==1
        assert all(rec[k]==r[k]==t[k]==new['records'][i][k]==control_native['records'][i][k]
                   for k in ('seed','bank','initial','slots'))
        assert rec['models'][START]==r['models'][START]==t['models'][START]
        assert logs[START]==r['logs'][START]==t['logs'][START]
        records.append(dict(**rec,logs=logs,files=stems))
        slot.append(ix)
    check_slots(np.stack(slot))
    report=dict(order=names,files=files,scale=.6,slots=37530,trials=102400,tasks=list(TASKS),
                records=records,manifest=STAMP,totals=summary(records,names))
    verify(report)
    assert report['totals'][START]==prev['totals'][START]
    assert report['totals'][START]==ref100['totals'][START]
    panel={n:indicators(*np.stack(v,axis=1)) for n,v in pieces.items()}
    for n,p in panel.items():
        for k,m in zip(('clean','safety','timeout'),('by_task','safety','timeout'),strict=True):
            assert p[k].sum((0,2)).tolist()==report['totals'][n][m]
    report['comparisons']={a+'_'+b:pair(panel[a],panel[b]) for i,a in enumerate(names) for b in names[:i]}
    data,counts=outcomes(root,report,cells,dict(zip(CODES,(panel[k] for k in cells),strict=True)))
    report['secondary']=analyze(data[None],np.stack(slot),True)
    report['counts']=counts
    assert report['secondary']['slots']==37530
    return (report,panel,np.stack(slot)) if include else report


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(inspect(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))
