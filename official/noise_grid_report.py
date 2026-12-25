"""Full six-level sweep with slot-paired intervals and bank-level cross-fitting."""
from itertools import combinations
from pathlib import Path
import json
import sys
import numpy as np
import torch

from common_outcomes import analyze,TYPES
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import TASKS,STAMP,verify,SEEDS
from global_suite import lanes
from long_panel import indicators
from noise_grid import NAMES,PINS,CARDS,GRID,FILE,HERE,checkpoint,key,sources,make
from replica_metric import check_slots
from state_risk import digest

PROOF='0bd1e7b4331382efd8c4d6b9eb704357d2db9c89cb97bda95a9cda6c1a73defe'
PROGRAM='1b8dc6a0de218b8cb9b4829712a1a0928ee3c0f61b63164e83475ff6da3c9350'
HOOK='4cdd130d29e6ef9dca8ccf6058c8ef89419a02b60f84f99c233b751df58b9d65'
FILES={'r':'steady84plain84.json','o':'stride85ppo84.json'}


def design(levels):
    assert levels in ((0,5),(0,3,5),GRID)
    out={f'{m}{a}_{b}':{key(m,a):1,key(m,b):-1}
         for m in NAMES for a,b in combinations(levels,2)}
    out.update({f'r_o{i}':{key('r',i):1,key('o',i):-1} for i in levels})
    assert len(out)==len(levels)**2
    return out


def receipt(k,i,seed):
    lines=Path(f'five-{k}-{seed}.log').read_text().splitlines()
    entry='mean_only.py' if i==0 else 'evaluate.py'
    def rows(name):
        return [x for x in lines if x.startswith(name+' ')]
    assert rows('INFERENCE_78')==[f'INFERENCE_78 {k} {entry} {PROGRAM} {HOOK}']
    assert rows('MEAN_ACTIONS')==([f'MEAN_ACTIONS {k} 1 3000 {HOOK}'] if i==0 else [])


def collect(root,levels):
    assert digest(FILE)==PROOF and digest(HERE/'noise_grid.py')==PROGRAM
    assert digest(HERE/'mean_only.py')==HOOK
    orig=sources(root)
    spec=json.loads(FILE.read_bytes())
    assert spec==make(root,False,orig)
    records=[]
    slots=[]
    old={}
    manifest={FILE.name:PROOF}
    for m,path in FILES.items():
        z=json.loads(Path(path).read_bytes())
        manifest[path]=digest(Path(path))
        assert z['training'][NAMES[m]]==orig[m][1] and z['machine']=='original'
        assert z['totals'][NAMES[m]]['sha']==PINS[m]
        old[m]=z
    assert verify(old['r'])==verify(old['o'])
    models={key(m,i):(key(m,i),orig[m][0] if i==5 else checkpoint(root,key(m,i)))
            for m in NAMES for i in levels}
    panels={k:[] for k in models}
    for j,(seed,stamp) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        rec,raw,slot=audit(folder,seed,models)
        logs={}
        for m in NAMES:
            for i in levels:
                k=key(m,i)
                row=rec['models'][k]
                assert row['sha']==(PINS[m] if i==5 else spec['models'][k]['sha'])
                logs[k]=five_log('original',k,seed,row,models[k][1],
                                 orig[m][1]['log'] if i==5 else PROOF,folder)
                assert logs[k]['gpu']==CARDS[m][j]
                if i==5:
                    r=old[m]['records'][j]
                    assert logs[k]==r['logs'][k] and row==r['models'][k]
                else:
                    receipt(k,i,seed)
                panels[k].append(lanes(folder/(k+'.json'),row,raw[k]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    slots=np.stack(slots)
    check_slots(slots)
    d=dict(machine='original',order=list(models),inputs=manifest,records=records,
           manifest=STAMP,trials=102400,slots=37530,tasks=list(TASKS),
           totals=summary(records,list(models)),gpu=CARDS,levels=list(levels))
    assert verify(d)==verify(old['o'])
    data={k:indicators(*np.stack(y,axis=1)) for k,y in panels.items()}
    for k,t in d['totals'].items():
        assert t['by_task']==data[k]['clean'].sum((0,2)).tolist()
        assert t['safety']==data[k]['safety'].sum((0,2)).tolist()
        assert t['timeout']==data[k]['timeout'].sum((0,2)).tolist()
    for m,k in NAMES.items():
        assert old[m]['totals'][k]==d['totals'][k]
    return d,data,slots


def select(x):
    """Rows increase with scale. np.argmax resolves exact ties towards the smaller scale."""
    assert x.shape==(6,5) and x.dtype.kind in 'iu' and x.min()>=0 and x.max()<=20480
    y=x.astype(np.int64)
    scores=y.sum(1)
    win=int(scores.argmax())
    train=scores[:,None]-y
    choices=train.argmax(0)
    kept=y[choices,np.arange(5)]
    for j,i in enumerate(choices):
        assert i==max(GRID,key=lambda ix:int(sum(y[ix,b] for b in range(5) if b!=j)))
    return dict(chosen=win,total=int(scores[win]),selected=choices.tolist(),
                training_totals=train.tolist(),test=kept.tolist(),by_bank=y.tolist(),
                frequency=np.bincount(choices,minlength=6).tolist(),combined=int(kept.sum()))


def crossfit(data):
    out={}
    held={}
    for m in NAMES:
        panel=[data[key(m,i)] for i in GRID]
        x=np.stack([v['clean'].sum((1,2)) for v in panel])
        r=select(x)
        v={f:np.stack([panel[i][f][j] for j,i in enumerate(r['selected'])]) for f in TYPES}
        assert v['clean'].sum((1,2)).tolist()==r['test']
        assert np.all(v['clean'].astype(int)+v['safety']+v['timeout']==1)
        out[m]=dict(**r,by_task={f:t.sum((0,2)).tolist() for f,t in v.items()})
        held[m]=v['clean'].astype(int)
    delta=held['r']-held['o']
    net=int(delta.sum())
    assert net==out['r']['combined']-out['o']['combined']
    return dict(groups=out,net=net,by_bank=delta.sum((1,2)).tolist(),by_task=delta.sum((0,2)).tolist())


def run(root,levels):
    rules=design(levels)
    d,data,slots=collect(root,levels)
    if levels!=GRID:
        return d
    a=analyze(data,slots,rules,5000)
    for label,s in rules.items():
        first,second=s
        assert (s[first],s[second])==(1,-1)
        u,v=data[first]['clean'],data[second]['clean']
        row=a['contrasts'][label]['clean']
        row.update(wins=int((u&~v).sum()),losses=int((v&~u).sum()))
        assert row['wins']-row['losses']==row['net']==d['totals'][first]['success']-d['totals'][second]['success']
    assert a['family']==36
    return dict(**d,**a,selection=crossfit(data))


if __name__=='__main__':
    torch.set_num_threads(2)
    levels={'zero':(0,5),'anchor':(0,3,5),'full':GRID}[sys.argv[2]]
    print(json.dumps(run(Path(sys.argv[1]),levels),allow_nan=False,indent=2))
