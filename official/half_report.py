"""Confirm matched operators at three local scales with one five-contrast family."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from common_outcomes import analyze
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import TASKS,STAMP,verify
from global_suite import lanes
from long_panel import indicators
from noise_grid import CARDS,key,checkpoint
from noise_grid_report import receipt,PROOF as GRID_PROOF
from half_source import HALF,FILE2,make,endpoint
from replica_metric import check_slots
from state_risk import digest

PROOF='abb57649402e49b48c0ae4dd1b621a75cb6d78f5fc5bcd3bcb9665cb082784a4'
PROGRAM='b9151bb77fd5999fe6401cedee7ba63c8b3f713b9048e70c144ad2937c9613bc'


def design():
    out={k+'_'+str(i):{k:1,key(m,i):-1} for k,m in HALF.items() for i in (2,3)}
    out['risk_official']={'h78r':1,'h78o':-1}
    return out

def run(root):
    spec=json.loads(FILE2.read_bytes())
    assert spec==make(root,False) and spec['program']==PROGRAM and digest(FILE2)==PROOF
    grid=Path('noiseGrid78full.json')
    prior=json.loads(grid.read_bytes())
    assert prior['family']==36 and prior['levels']==list(range(6))
    assert prior['inputs']['noiseGrid78.json']==GRID_PROOF==spec['grid']
    models={}
    for k,m in HALF.items():
        models[k]=(k,endpoint(root,k))
        for i in (2,3):
            name=key(m,i)
            models[name]=(name,checkpoint(root,name))
    records=[]
    slots=[]
    panels={k:[] for k in models}
    for j,(seed,stamp) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        rec,raw,slot=audit(folder,seed,models)
        old=prior['records'][j]
        logs={}
        for k in models:
            row=rec['models'][k]
            hop=k in HALF
            m=HALF[k] if hop else k[3]
            logs[k]=five_log('original',k,seed,row,models[k][1],PROOF if hop else GRID_PROOF,folder)
            assert logs[k]['gpu']==CARDS[m][j]
            if hop:
                assert row['sha']==spec['models'][k]['sha']
                lines=Path(f'five-{k}-{seed}.log').read_text().splitlines()
                flags=[q for q in lines if q.startswith(('HALF_78 ','MEAN_ACTIONS ','INFERENCE_78 '))]
                assert flags==[f'HALF_78 {k} evaluate.py {PROGRAM} 0.5']
            else:
                assert old['models'][k]==row and old['logs'][k]==logs[k]
                receipt(k,int(k[-1]),seed)
            panels[k].append(lanes(folder/(k+'.json'),row,raw[k]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    slots=np.stack(slots)
    check_slots(slots)
    d=dict(machine='original',order=list(models),records=records,manifest=STAMP,inputs={
        FILE2.name:PROOF,grid.name:digest(grid)},tasks=list(TASKS),trials=102400,slots=37530,
        totals=summary(records,list(models)),gpu=CARDS)
    assert verify(d)==verify(prior)
    data={k:indicators(*np.stack(y,axis=1)) for k,y in panels.items()}
    for k,t in d['totals'].items():
        for f,g in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert t[g]==data[k][f].sum((0,2)).tolist()
        if k not in HALF:
            assert t==prior['totals'][k]
    rules=design()
    a=analyze(data,slots,rules,5000)
    for name,c in rules.items():
        first,second=c
        assert (c[first],c[second])==(1,-1)
        u,v=data[first]['clean'],data[second]['clean']
        row=a['contrasts'][name]['clean']
        row.update(wins=int((u&~v).sum()),losses=int((v&~u).sum()))
        assert row['wins']-row['losses']==row['net']==d['totals'][first]['success']-d['totals'][second]['success']
    assert a['family']==5
    return dict(**d,**a)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
