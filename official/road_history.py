"""Exploratory trends in four successful policies and the same sevenfold bank without restarts."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from five_banks import BANKS
from five_development import five_log,summary
from search_scoring import audit,digest
from fixed_five import verify,TASKS
from replica_metric import check_slots
from seven_stats import draw_by_task
from road_stats import slope
from probe_stats import intervals
from global_suite import lanes

HERE=Path(__file__).resolve().parent
ARMS={'D':'deepbag','DR':'backdeep','F':'holdfour','A':'stepwise','CR':'forcestay'}
AGES=tuple(range(85,101))
ORDER=('D','DR','F','A','CR')
assert TASKS[-1]=='rj45'


def address(a,m):
    assert a in AGES and m in ARMS
    k=((a+3)//4)*4
    tag=ARMS[m]
    if m=='CR':
        if a<89:
            tag='forceback'
        prefix='force' if a<=92 else 'gap' if a<96 else 'far'
        mark='w' if a<=92 else 'j'
    else:
        prefix='clock' if a<=88 else 'seven'
        mark='w' if a<=88 else 'q'
    return f'{prefix}Point{a}.json',f'{mark}{k}{tag}{a}'


def point(root,a,methods):
    files={}
    items={}
    tables={}
    for m in methods:
        f,n=address(a,m)
        if f not in files:
            files[f]=digest(HERE/f)
            assert digest(Path(f))==files[f]
            d=json.loads((HERE/f).read_bytes())
            verify(d)
            assert d['trials']==102400 and d['slots']==37530 and d['at']==a*1000
            tables[f]=d
        d=tables[f]
        assert n in d['order'] and d['training'][n]['age']==a*1000
        assert d['training'][n]['sha']==d['totals'][n]['sha']
        items[m]=(n,d)
    values=[]
    positions=[]
    records=[]
    for j,(seed,h) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        source={}
        for n,d in items.values():
            log=Path(f'five-{n}-{seed}.log')
            assert digest(log)==d['records'][j]['logs'][n]['log']
            start,=[u for u in log.read_text().splitlines() if u.startswith('EVAL_START ')]
            path=Path(start.split()[-1])
            assert path.resolve().is_relative_to((root/'transport50'/'review').resolve())
            assert path.name==f'model_{a}000.pt'
            source[n]=(n,path)
        rec,raw,slots=audit(folder,seed,source)
        measures=[]
        for n,d in items.values():
            row=d['records'][j]
            assert all(rec[v]==row[v] for v in ('bank','seed','initial','slots'))
            r=rec['models'][n]
            assert r==row['models'][n] and r['sha']==d['training'][n]['sha']
            evidence=five_log('original',n,seed,r,source[n][1],d['training'][n]['log'],folder)
            assert row['logs'][n]==evidence and evidence['gpu']==(0,0,1,0,1)[j]
            measures.append(lanes(folder/(n+'.json'),r,raw[n])[0])
        records.append(rec)
        values.append(np.stack(measures,-1))
        positions.append(slots)
    x=np.stack(values).astype(np.int8)
    ix=np.stack(positions)
    check_slots(ix)
    for n,d in items.values():
        assert summary(records,[n])[n]==d['totals'][n]
    return x,ix,files


def effects(rates,ages,methods):
    assert rates.shape[-2:]==(len(ages),len(methods))
    out={}
    for i,m in enumerate(methods):
        x=rates[...,i]
        out[m+'_gain']=x[...,-4:].mean(-1)-x[...,:4].mean(-1)
        out[m+'_recent']=x[...,-4:].mean(-1)-x[...,-8:-4].mean(-1)
        out[m+'_slope']=slope(ages,x)
    return out


def analyze(x,slots,ages,methods,reps=5000):
    assert x.shape==(*slots.shape,len(ages),len(methods)) and np.isin(x,[0,1,2]).all()
    assert ages in (AGES,AGES[:12]) and methods in (ORDER,ORDER[:4])
    y=(x==0)
    seed=117085+len(ages)*10+len(methods)
    trials=slots.size
    z=y.sum((0,1,2))
    pt=effects(z*(100./trials),ages,methods)
    boot=draw_by_task(y.reshape(*slots.shape,-1),slots,reps,seed).mean(0)
    b=effects(boot.reshape(reps,len(ages),len(methods)),ages,methods)
    joint=intervals(pt,b,tuple(pt))
    assert all(r['joint'] for r in joint['items'].values())
    counts=np.stack([(x==c).sum((0,2)) for c in range(3)])
    assert (counts.sum(0)==trials//5).all()
    window=counts.reshape(3,5,-1,4,len(methods)).mean(3)
    without=[]
    for i in range(len(ages)):
        pick=np.arange(len(ages))!=i
        t=np.array(ages)[pick]
        v=np.stack([slope(t,u[pick]) for u in z.T])
        without.append(v.tolist())
    return dict(**joint,seed=seed,reps=reps,trials=trials,slots=sum(len(set(k)) for bank in slots for k in bank),
                methods=methods,ages=ages,tasks=TASKS,window=window.tolist(),counts=counts.tolist(),
                slope_cases_without=without)


def read(root,ages,methods):
    inputs={}
    data=[]
    positions=None
    for a in ages:
        x,ix,files=point(root,a,methods)
        inputs.update(files)
        if positions is None:
            positions=ix
        np.testing.assert_array_equal(positions,ix)
        data.append(x)
    out=analyze(np.stack(data,-2),positions,ages,methods)
    return dict(**out,inputs=inputs)


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    ages,arms={'early':(AGES[:12],ORDER[:4]),'seven':(AGES,ORDER[:4]),'all':(AGES,ORDER)}[sys.argv[2]]
    print(json.dumps(read(root,ages,arms),indent=2,allow_nan=False))
