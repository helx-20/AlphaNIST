"""Track speed and clean outcomes across four continuous 54k to 59k segments."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

import adaptive_compare
from development_pairs import estimate
from five_banks import BANKS
from five_development import existing, run as three
from fixed_five import verify,STAMP,SEEDS,TASKS
from refresh_training import NAMES
from search_scoring import batch,expected
from slowdown import outcomes,transition
from state_risk import digest,load


AGES=(55,57,59)
ARMS=('plain','fixed','fresh','adaptive')
CUTS=(100,200,350,375)


def checked(root,age,train):
    k=age*1000
    p=Path(f'refreshFive{k}.json')
    q=Path(f'adaptiveFive{k}.json')
    common=json.loads(p.read_bytes())
    all_four=json.loads(q.read_bytes())
    verify(common)
    verify(all_four)
    assert common==three(root,k)
    assert all_four==adaptive_compare.run(root,k)
    assert all_four['previous']==digest(p)
    assert all_four['order']==[a+str(age) for a in ARMS]
    for arm in ARMS:
        name=arm+str(age)
        r=train[arm]
        row,=[a for a in r['trace'] if a['updates']==k-53000]
        assert row['sha']==all_four['totals'][name]['sha']
        if arm!='adaptive':
            assert common['training'][name]==dict(log=r['log'],sha=row['sha'])
            assert common['totals'][name]==all_four['totals'][name]
    return all_four,dict(refresh=digest(p),adaptive=digest(q))


def read(root):
    train={}
    files={}
    for a,s in {**NAMES,'adaptive':'AdaptiveS68U5000'}.items():
        f=Path(s+'.json')
        d=json.loads(f.read_bytes())
        assert d['stem']==s and not d['solver_faults'] and d['total']['steps']==1310720000
        assert digest(Path(s+'.log'))==d['log']
        files[a]=digest(f)
        train[a]=d
    audited=json.loads(Path('RefreshMeanS68U5000Audit.json').read_bytes())
    assert audited['training']==train['fresh'] and audited['reference']==files['fixed']
    verified={}
    for year in AGES:
        verified[year],files[str(year)]=checked(root,year,train)
    panel,sl=read_lanes(root,list(verified.values()))
    assert len(panel)==12
    return panel,sl,files


def read_lanes(root,reports):
    """Read all arms at identical lane positions. Only closed five-table reports are accepted."""
    assert reports
    for report in reports:
        verify(report)
    keys=[name for report in reports for name in report['order']]
    assert len(set(keys))==len(keys)
    panel={k:[] for k in keys}
    slots=[]
    hashes=set()
    for b,seed in enumerate(SEEDS):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==BANKS[seed]
        cells=load(folder/'bank.pt')['cells'].long()
        ix=[expected(cells,seed+i) for i in range(8)]
        tags=(cells[torch.tensor(ix)]//5).tolist()
        slots.append(batch(ix))
        signature=None
        for report in reports:
            wave=report.get('wave',report.get('at'))
            assert wave in (55,55000,57000,59000)
            entry=report['records'][b]
            assert entry['bank']==BANKS[seed] and entry['seed']==seed
            for m in report['order']:
                archived=seed==8741 and not m.startswith('adaptive')
                location,key=existing(root,m,wave) if archived else (folder,m)
                path=location/(key+'.json')
                row=entry['models'][m]
                assert digest(path)==row['record'] and row['record'] not in hashes
                hashes.add(row['record'])
                data=json.loads(path.read_bytes())
                assert data['bank']==BANKS[seed] and data['horizon_steps']==375 and data['quick_per_task']==4096
                trials=data['trials']
                assert len(trials)==8 and [x['slots'] for x in trials]==ix
                assert [x['initial'] for x in trials]==entry['initial']
                assert [x['seed'] for x in trials]==list(range(seed,seed+8))
                assert [x['tag'] for x in trials]==tags
                ids=[(x['seed'],x['lane'],x['task'],x['tag'],x['initial'],x['names']) for x in trials]
                if signature is None:
                    signature=ids
                assert ids==signature
                point=54000 if wave==55 else wave
                for x in trials:
                    assert x['model']==f'model_{point}.pt' and x['sha']==row['sha']
                    assert x['excluded']==0 and x['factor']==.9 and x['lane']==list(range(2560))
                    assert x['task']==[x['names'].index(name) for name in TASKS for _ in range(512)]
                length=np.asarray([x['length'] for x in trials])
                label,_=outcomes(np.asarray([x['outcome'] for x in trials]),length)
                y,t=batch(label),batch(length)
                assert all((y==j).sum(1).tolist()==row[k] for j,k in enumerate(('by_task','safety','timeout')))
                assert all(((y==0)&(t<=cut)).sum(1).tolist()==row['completed_by'][str(cut)] for cut in CUTS)
                panel[m].append(np.stack((y,t)))
    sl=np.stack(slots)
    assert sl.shape==(5,5,4096) and len(hashes)==5*len(keys)
    assert sum(len(np.unique(t)) for bank in sl for t in bank)==37530
    return {m:np.stack(rows,axis=1) for m,rows in panel.items()},sl


def indicators(y,t):
    assert y.shape==t.shape and np.isin(y,[0,1,2]).all()
    assert t.dtype.kind in 'iu' and np.all((t>=1)&(t<=375)) and (t[y==2]==375).all()
    return dict(by100=(y==0)&(t<=100),by200=(y==0)&(t<=200),by350=(y==0)&(t<=350),
                clean=y==0,safety=y==1,timeout=y==2)


def comparisons(panel,slots,reps=5000):
    """All-lane differences. The 55k gap is measured before refreshed scores can act."""
    assert set(panel)=={m+str(i) for m in ARMS for i in AGES}
    data={}
    totals={}
    for m,(y,t) in panel.items():
        assert y.shape==slots.shape
        outcomes=indicators(y,t)
        for k,v in outcomes.items():
            data[f'{m}_{k}']=v
        totals[m]={k:v.sum((0,2)).tolist() for k,v in outcomes.items()}
    pairs={}
    for k in ('by100','clean','safety','timeout'):
        for a in ARMS:
            pairs[f'{a}_drift_{k}']={f'{a}59_{k}':1,f'{a}55_{k}':-1}
        pairs['fresh_relative_drift_'+k]={f'fresh59_{k}':1,f'fixed59_{k}':-1,
                                        f'fresh55_{k}':-1,f'fixed55_{k}':1}
        for j in AGES:
            pairs[f'update{j}_{k}']={f'fresh{j}_{k}':1,f'fixed{j}_{k}':-1}
    ans=estimate(data,slots,pairs,reps=reps)
    for k in [a+'_drift' for a in ARMS]+['fresh_relative_drift',*[f'update{i}' for i in AGES]]:
        assert sum(ans[k+'_'+v]['net'] for v in ('clean','safety','timeout'))==0
    for k in ('by100','clean','safety','timeout'):
        assert ans['fresh_relative_drift_'+k]['net']==ans['update59_'+k]['net']-ans['update55_'+k]['net']
    return totals,ans


def drift(panel,slots):
    common=np.stack([v[0]==0 for v in panel.values()]).all(0)
    assert common.any()
    rows={}
    new={}
    for arm in ARMS:
        x,t=panel[arm+'55']
        y,u=panel[arm+'59']
        assert x.shape==y.shape==slots.shape
        a=(x==0)&(t<=100)
        b=(x==0)&(t>100)
        new[arm]=(x==0)&(y==2)
        def event(mask):
            return dict(n=int(mask.sum()),to_timeout=int((mask&(y==2)).sum()),to_safety=int((mask&(y==1)).sum()))
        step=u[common].astype(np.int64)-t[common].astype(np.int64)
        rows[arm]=dict(transition=transition(x,y),common_mean=[float(panel[arm+str(j)][1][common].mean()) for j in AGES],
                       slower=int((step>0).sum()),faster=int((step<0).sum()),fast_55=event(a),slow_55=event(b))
        assert rows[arm]['transition'][0][2]==int(new[arm].sum())
    # Same lane and same bank. Repeated occurrences of a slot are collapsed only in the slot counts.
    overlap={}
    def distinct(mask):
        return {(j,int(s)) for j in range(len(slots)) for s in np.unique(slots[j][mask[j]])}
    for i,a in enumerate(ARMS):
        for b in ARMS[i+1:]:
            x,y=new[a],new[b]
            p,q=distinct(x),distinct(y)
            overlap[a+'_'+b]=dict(common_lanes=int((x&y).sum()),union_lanes=int((x|y).sum()),
                                   slots=[len(p),len(q)],common_slots=len(p&q))
    return dict(common=int(common.sum()),arms=rows,clean_to_timeout=overlap)


def run(root):
    panel,slots,files=read(root)
    table,contrasts=comparisons(panel,slots)
    return dict(manifest=STAMP,banks=list(SEEDS),tasks=list(TASKS),trials=slots.size,
                files=files,counts=table,changes=contrasts,paired=drift(panel,slots))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
