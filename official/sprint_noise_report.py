"""Two simultaneous endpoint comparisons at 60% action noise, independent of the native decision."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from dose_report import collect
from fixed_five import TASKS,STAMP,verify
from global_suite import lanes
from grow_progress import same
from five_development import audit,five_log,summary
from long_panel import indicators
from rank_sensitivity import draw_by_task
from renew_report import pair
from replica_metric import check_slots
from sprint_noise import ID,NATIVE,FILE,CARDS,SEEDS,MULT,make,path,digest,BANKS,sprint_source

CODE='545451f134336d7d869639df7a8dd945fd584095fccf152099444331c1e1c286'
PRIOR='4a26552ae3505164e90c6d21c88048f6bbce987b3d74ebb27976f4cc591c1169'
BASE=('z76r80','z76p80')
NAMES=('plain','price')


def compare(panel,slots,reps=5000):
    assert set(panel)=={ID,*BASE}
    val=np.stack([panel[ID]['clean'].astype(np.int8)-panel[c]['clean'].astype(np.int8) for c in BASE],-1)
    assert val.shape==(*slots.shape,2)
    theta=val.mean((0,1,2))*100
    dist=draw_by_task(val,slots,reps).mean(0)
    se=dist.std(0,ddof=1)
    ok=se>1.e-11
    critical=None
    if ok.any():
        critical=float(np.quantile(np.max(np.abs((dist[:,ok]-theta[ok])/se[ok]),axis=1),.95))
    rows={}
    for j,(arm,k) in enumerate(zip(NAMES,BASE,strict=True)):
        p=pair(panel[ID],panel[k])
        t=float(theta[j])
        assert np.isclose(t,p['clean']['net']*100./slots.size)
        h=critical*float(se[j]) if ok[j] else None
        rows[arm]=dict(counts=p,pp=t,se=float(se[j]),joint=None if h is None else [t-h,t+h])
    return dict(family=2,seed=7341,draws=reps,critical=critical,rows=rows)


def run(root):
    base=Path('doseResult76.json')
    assert digest(base)==PRIOR
    old=json.loads(base.read_bytes())
    previous,raw,tape=collect(root,['base','last'])
    same(previous,old,['s80plain80','n80price80'])
    for n in BASE:
        assert previous['totals'][n]==old['totals'][n]
        for r,s in zip(previous['records'],old['records'],strict=True):
            assert all(r[k][n]==s[k][n] for k in ['models','logs'])
    f=Path('sprintPoint80.json')
    ref=json.loads(f.read_bytes())
    verify(ref)
    receipt=json.loads(FILE.read_bytes())
    assert receipt==make(root,False) and receipt['program']==CODE
    scaled=path(root)
    orig,data=sprint_source.source(root,NATIVE)
    assert receipt['source']==data['sha'] and receipt['gate']==ref['gate']
    paths={NATIVE:(NATIVE,orig),ID:(ID,scaled)}
    records=[]
    bits=[]
    slots=[]
    for i,(s,h) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert s==SEEDS[i] and digest(folder/'bank.pt')==h
        rec,y,b=audit(folder,s,paths)
        logs={}
        for n,sha,token in [(ID,receipt['sha'],digest(FILE)),(NATIVE,data['sha'],data['log'])]:
            row=rec['models'][n]
            assert row['sha']==sha
            logs[n]=five_log('original',n,s,row,paths[n][1],token,folder)
            assert logs[n]['gpu']==CARDS[i]
        lines=Path(f'five-{ID}-{s}.log').read_text().splitlines()
        assert [u for u in lines if u.startswith(('SPRINT_SCALE ','MEAN_ACTIONS '))]==[
            f'SPRINT_SCALE {ID} evaluate.py {CODE} sprint {MULT}']
        records.append(dict(**rec,logs=logs))
        bits.append(lanes(folder/(ID+'.json'),rec['models'][ID],y[ID]))
        slots.append(b)
    d=dict(manifest=STAMP,machine='original',order=list(paths),records=records,training={NATIVE:data},
           slots=37530,trials=102400,tasks=list(TASKS),devices=CARDS,gate=ref['gate'],multiplier=MULT,
           files={f.name:digest(f),FILE.name:digest(FILE),base.name:PRIOR},totals=summary(records,list(paths)))
    same(d,ref,[NATIVE])
    assert verify(d)==verify(previous)
    slots=np.stack(slots)
    check_slots(slots)
    np.testing.assert_array_equal(slots,tape)
    panel={n:raw[n] for n in BASE}
    panel[ID]=indicators(*np.stack(bits,1))
    d['comparison']={n:old['totals'][n] for n in BASE}
    for n,z in panel.items():
        totals=(d['totals'] if n==ID else d['comparison'])[n]
        for k,col in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert z[k].sum((0,2)).tolist()==totals[col]
    d['stats']=compare(panel,slots)
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
