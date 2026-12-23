"""Full five-table comparisons to the longer official adaptive continuation."""
import json
from pathlib import Path
import sys

import numpy as np

from adaptive_audit import stem
from five_banks import BANKS,BASE,OFFICIAL,locate
from five_development import audit,combine,existing,five_log,plan,summary,BANK_MANIFEST
from joint_compare import verified
from state_risk import digest


def model_id(k):
    assert k in (55000,57000,59000)
    return 'adaptive'+str(k//1000)


def get(check):
    s=stem(5000)
    record=Path(s+'.json')
    log=Path(s+'.log')
    r=json.loads(record.read_bytes())
    assert r['parent']==OFFICIAL and r['seeds']==[68,69] and not r['solver_faults']
    assert r['total']['steps']==5000*8192*32 and r['log']==digest(log)
    assert r['stem']==s and len(r['trace'])==25
    assert [m['updates'] for m in r['trace']]==list(range(1200,6001,200))
    row,=[m for m in r['trace'] if m['updates']==check-53000]
    path=verified(log,check,offset=1000)
    assert row['sha']==digest(path)
    return path,row['sha'],r['log']


def job(root,machine,key,seed):
    assert machine=='original' and seed in BANKS
    check,=[i for i in (55000,57000,59000) if model_id(i)==key]
    folder=root/'fiveBanks'/str(seed)
    assert not any((folder/(key+t)).exists() for t in ('.json','-summary.json'))
    assert digest(folder/'bank.pt')==BANKS[seed]
    return folder,*get(check),BANKS[seed]


def verify_report(report,check):
    machine,others=plan(check)
    assert report['wave']==check and report['order']==others and report['machine']==machine=='original'
    assert report['trials']==102400 and report['manifest']==BANK_MANIFEST and report['slots']==37530
    assert [v['seed'] for v in report['records']]==list(BANKS)
    assert report['reference']==others[0]
    assert summary(report['records'],others)==report['totals']
    return others


def run(root,check):
    method=model_id(check)
    path=Path(f'refreshFive{check}.json')
    report=json.loads(path.read_bytes())
    others=verify_report(report,check)
    order=others+[method]
    paths={m:locate('original',m) for m in others}
    paths[method]=get(check)
    assert len(set(q[1] for q in paths.values()))==4
    for key in others:
        assert report['training'][key]==dict(sha=paths[key][1],log=paths[key][2])
    entries=[]
    ys=[]
    slots=[]
    for old in report['records']:
        seed=old['seed']
        target=root/'fiveBanks'/str(seed)
        y={}
        row={k:old[k] for k in ('seed','bank','initial','slots')}
        models={}
        logs={}
        for name in order:
            folder,key=(existing(root,name,check) if seed==8741 and name in others else (target,name))
            model,sha,trainlog=paths[name]
            base,raw,ix=audit(folder,seed,{name:(key,model)})
            sub=base.pop('models')[name]
            assert base==row and row['bank']==BANKS[seed] and sub['sha']==sha
            if folder==target:
                logs[name]=five_log('original',name,seed,sub,model,trainlog,folder)
            if name in others:
                assert sub==old['models'][name] and logs.get(name)==old['logs'].get(name)
            if not y:
                slots.append(ix)
            assert np.array_equal(slots[-1],ix)
            y.update(raw)
            models[name]=sub
        ys.append(y)
        entries.append(dict(**row,models=models,logs=logs))
    totals=summary(entries,order)
    assert all(totals[k]==report['totals'][k] for k in others)
    comparisons=combine(ys,slots,order,method,others)
    return dict(at=check,from_base_steps=(check-53000)*8192*32,steps=(check-54000)*8192*32,
                start=BASE,adaptive_parent=OFFICIAL,adaptive_audit=digest(Path(stem(5000)+'.json')),
                previous=digest(path),manifest=BANK_MANIFEST,order=order,reference=method,totals=totals,
                trials=102400,slots=37530,contrasts=comparisons,records=entries)


if __name__=='__main__':
    root=Path(sys.argv[1])
    if len(sys.argv)==5:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4])))
    else:
        assert len(sys.argv)==3
        print(json.dumps(run(root,int(sys.argv[2])),allow_nan=False,indent=2))
