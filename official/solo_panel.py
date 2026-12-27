"""Six-arm paired attribution. Re-read all per-lane trials for the first segment."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from aim_teacher import record
from aim_panel import label,reference,evidence,GATE,LOCK
from aim_live import BUNDLE,ranking
from focus_panel import check_stream
from slot_probe import read
from solo_build import PLAN,ARMS as NEW
from solo_stats import analyze,AGES,ARMS,ORDER
from five_development import audit,five_log,summary
from five_banks import BANKS
from fixed_five import verify,STAMP,TASKS
from global_suite import batch
from replica_metric import check_slots
from state_risk import digest
import solo_source as src

assert tuple(NEW)==ARMS[-2:] and tuple(NEW.values())==ARMS[2:4]


def tag(m,a):
    assert (m,a) in ORDER
    return src.key(72,m,a) if m in NEW else label(m,a)


def check_rank(r,p,m,i,ticks,parent):
    assert r['seed']==p['seed']==74+i and r['steps']==ticks*4096 and p['ticks']==ticks
    tree=r['branches']
    assert tree['potential']>0 and tree['decisions']==tree['empty']==ticks//8-1
    assert tree['copies']==tree['skipped']==tree['cross_task']==0 and tree['by_task']==[0]*5
    assert all(tree[k]['steps']==tree[k]['steps_past_block']==0 for k in ('second','original'))
    assert all(p[k]==0 for k in ('count','paired','crossed','exits','active','src_end','dst_end','both','matched'))
    assert p['snapshots']>0 and 0<=p['error']<2.e-5
    c=p['contrast']
    assert c['tag']==m and not c['shared'] and not c['bonus']
    assert len(c['groups'])==4 and all(not any(x.values()) for x in c['groups'].values())
    v=p['advice']
    s=v['sums']
    assert v['bundle']==BUNDLE and v['active'] and v['origin']==parent
    assert v['checked']>0 and s['n']==r['steps'] and s['u2']>0 and s['h2']>0
    assert s['desired2']>0
    g=int(m=='solostep')
    np.testing.assert_allclose(s['residual2'],s['d2']+g*(s['desired2']-2*s['u_d']),rtol=1.e-10,atol=1.e-7)
    return dict(seed=r['seed'],steps=r['steps'],potential=tree['potential'],copies=0,
                completed=r['completed'],checked=v['checked'],feedback=s)


def receipt(r,m,n,base):
    assert m in NEW and n in (36,4000) and r['stem']==f'Renew{m.capitalize()}S74U{n}'
    assert r['parent']==r['start']==base['parent']
    assert r['ticks']==32*n and r['age']==72000+n and r['updates']==r['entropy_on']==n
    assert r['solver_faults']==r['entropy_off']==0 and r['model']['optimizer_steps']==20*(r['age']+1)
    assert [v['at'] for v in r['changes']]==([64000,128000] if n==4000 else [512,1152])
    assert all(r[k]==base[k] for k in ('first','initial','rule','fit','limit','center'))
    assert r['ranking']==ranking(NEW[m]) and r['total']['steps']==n*32*8192
    check_stream(r['actions'])
    assert len(r['ranks'])==len(r['pairing'])==2
    ranks=[check_rank(u,v,m,i,n*32,r['parent']) for i,(u,v) in
           enumerate(zip(r['ranks'],r['pairing'],strict=True))]
    assert r['total']['completed']==sum(x['completed'] for x in ranks)
    return dict(model=r['model']['sha'],parent=r['parent'],code=r['code'],log=r['log'],
                steps=r['total']['steps'],copies=0,potential=sum(t['potential'] for t in ranks),ranks=ranks)


def pack(root):
    assert digest(src.HERE/'AIM_SOLO_CN.md')==PLAN and digest(src.HERE/'AIM_TRAIN_CN.md')==LOCK
    files={'AIM_SOLO_CN.md':PLAN,'AIM_TRAIN_CN.md':LOCK}
    old={}
    for a in AGES:
        old[a]=read(reference(a),files)
        assert old[a]==evidence(a)
    prev=old[73]['training'][tag('baseredo',73)]
    stamps={}
    for m in NEW:
        for n in (36,4000):
            f=f'Renew{m.capitalize()}S74U{n}.json'
            stamps[f]=receipt(read(f,files),m,n,prev)
    paths={tag(m,a):src.source(root,tag(m,a)) for m in NEW for a in AGES}
    train={k:r[1] for k,r in paths.items()}
    for m in NEW:
        r=stamps[f'Renew{m.capitalize()}S74U4000.json']
        assert train[tag(m,76)]['sha']==r['model']
        assert r['code']==stamps[f'Renew{m.capitalize()}S74U36.json']['code']
        for a in AGES:
            n=tag(m,a)
            t=train[n]
            assert t['age']==1000*a and t['gate']==prev['gate']==GATE
            assert all(t[k]==prev[k] for k in ('parent','receipt','initial','first','rule','fit','limit','center'))
            check_stream(t['actions'])
    actors={k:(k,r[0]) for k,r in paths.items()}
    records=[]
    slots=[]
    outcomes=[]
    for i,(seed,h) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==h
        fresh,_,ids=audit(folder,seed,actors)
        logs={}
        panel=[]
        keys=None
        for m,a in ORDER:
            k=tag(m,a)
            if m in NEW:
                entry=fresh
                row=entry['models'][k]
                assert row['sha']==train[k]['sha']
                logs[k]=five_log('original',k,seed,row,paths[k][0],train[k]['log'],folder)
                assert logs[k]['gpu']==src.device(k,seed)==[0,0,1,0,1][i]
            else:
                entry=old[a]['records'][i]
                assert entry['models'][k]['sha']==old[a]['training'][k]['sha']
                assert entry['logs'][k]['gpu']==[0,0,1,0,1][i]
            assert all(entry[x]==fresh[x] for x in ('seed','bank','initial','slots'))
            y,keys=record(root,entry,k,keys)
            panel.append(y)
        np.testing.assert_array_equal(batch([v['slots'] for v in keys]),ids)
        slots.append(ids)
        outcomes.append(np.stack(panel,-1))
        records.append(dict(**fresh,logs=logs))
    slots=np.stack(slots)
    check_slots(slots)
    y=np.stack(outcomes)
    order=list(train)
    totals=summary(records,order)
    verify(dict(records=records,slots=37530,trials=102400,manifest=STAMP,order=order,totals=totals))
    combined={tag(m,a):(totals if m in NEW else old[a]['totals'])[tag(m,a)] for m,a in ORDER}
    assert len(set(v['sha'] for v in combined.values()))==len(ORDER)
    for j,key in enumerate(('by_task','safety','timeout')):
        assert (y==j).sum((0,2)).T.tolist()==[v[key] for v in combined.values()]
    return y,slots,dict(files=files,plan=PLAN,receipts=stamps,training=train,records=records,
                        totals=combined,tasks=list(TASKS),manifest=STAMP,slots=37530)


if __name__=='__main__':
    assert len(sys.argv)==2
    torch.set_num_threads(2)
    y,slots,meta=pack(Path(sys.argv[1]))
    print(json.dumps(dict(**meta,**analyze(y,slots)),indent=2,allow_nan=False))
