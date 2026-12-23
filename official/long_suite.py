"""Frozen five-bank evaluation for the entropy and rolling runs outside model selection."""
import json
from pathlib import Path
import sys
import torch

from five_banks import BANKS,BASE,OLD,locate
from five_development import audit,five_log,summary,BANK_MANIFEST
from fixed_five import TASKS,verify
from joint_compare import verified
from state_risk import digest


WEAKLONG='82f870876f77b37cbda6f3cec2a245df6ddcd3e41126c66430a5ce77e16ed0e5'
WEAK_PROOF='7eba899c6cfdf59bdcf356905064c5684e48cc1e934088a6c9ae02428fbf341e'
PLAIN_PROOF='166e82fbb9eb38e73d7512c4b188456729248c36e65070bff4574b52ce6ce999'
ROLL='SearchRollingS66U6000'
BONUS='EntropyOrdinaryS68U5000'
PLAIN='ExtendOrdinaryS68U5000'
TAIL={'endzero':'TailZeroS680U1000','endbonus':'TailBonusS680U1000'}
PLAIN_KEYS=['plain'+str(j) for j in range(55,60)]
BONUS_KEYS=['bonus'+str(j) for j in range(55,60)]
ROLL_KEYS=['rolling'+str(j) for j in range(54,60)]
ARMS={'entropy':('original',['ordinary',*PLAIN_KEYS,*BONUS_KEYS]),
      'tail':('original',['ordinary','bonus58','bonus59',*TAIL]),
      'rolling':('eight',['ordinary','weaklong',*ROLL_KEYS])}


def lookup(machine,key):
    assert machine in ('original','eight')
    if key=='ordinary':
        return locate(machine,key)
    if key=='weaklong':
        assert machine=='eight' and digest(Path('SearchWeaklongS66U1000.json'))==WEAK_PROOF
        path,sha,log=locate(machine,key)
        assert sha==WEAKLONG
        return path,sha,log
    if key in ROLL_KEYS:
        assert machine=='eight'
        stem,offset,n,entropy,seeds,parent=ROLL,0,6000,.006,[66,67],BASE
    elif key in PLAIN_KEYS+BONUS_KEYS:
        assert machine=='original'
        stem=PLAIN if key in PLAIN_KEYS else BONUS
        offset,n,entropy,seeds,parent=1000,5000,0. if key in PLAIN_KEYS else .006,[68,69],OLD
    else:
        assert machine=='original' and key in TAIL
        stem,offset,n,entropy,seeds=TAIL[key],5000,1000,0. if key=='endzero' else .006,[680,681]
        parent=lookup(machine,'bonus58')[1]
    proof=Path(stem+'.json')
    log=Path(stem+'.log')
    tr=json.loads(proof.read_bytes())
    assert tr['stem']==stem and tr['start']==parent and tr['solver_faults']==0
    assert tr['entropy']==entropy and tr['updates']==n and tr['log']==digest(log)
    assert tr['total']['steps']==n*8192*32 and tr['arm']=='control'
    assert [v['seed'] for v in tr['ranks']]==seeds
    assert [m['updates'] for m in tr['trace']]==list(range(offset+200,offset+n+1,200))
    assert tr['model']['sha']==tr['trace'][-1]['sha']
    if stem==PLAIN:
        assert digest(proof)==PLAIN_PROOF
    if stem==ROLL:
        audit_file=json.loads(Path('rollingAudit6000.json').read_bytes())
        assert audit_file['proof']==digest(proof) and audit_file['model']==tr['model']['sha']
        assert len(audit_file['fits'])==2 and len(audit_file['effects'])==2
    it=59000 if key in TAIL else int(key[-2:])*1000
    pt,=[t for t in tr['trace'] if t['updates']==it-53000]
    if offset!=5000:
        model=verified(log,it,offset=offset)
    else:
        model,=[Path(v.split()[1]) for v in log.read_text().splitlines()
                if v.startswith('VERIFIED ') and int(v.split()[2])==32000]
    assert model.name==f'model_{it}.pt' and digest(model)==pt['sha']
    return model,pt['sha'],tr['log']


def original(root,seed,key):
    if seed==8741 and key=='ordinary':
        return root/'revisit53','SearchOrdinaryS66U1000'
    if seed==8741 and key in PLAIN_KEYS:
        return root/'validation8741',PLAIN+'-'+key[-2:]+'000'
    return root/'fiveBanks'/str(seed),key


def job(root,machine,key,seed):
    assert seed in BANKS
    assert ((machine=='eight' and key in ROLL_KEYS) or
            (machine=='original' and (key in BONUS_KEYS or key in TAIL or key in ('plain56','plain58'))))
    folder,label=original(root,seed,key)
    assert folder==root/'fiveBanks'/str(seed) and label==key
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(key+t)).exists() for t in ('.json','-summary.json'))
    return folder,*lookup(machine,key),BANKS[seed]


def run(root,experiment):
    machine,order=ARMS[experiment]
    training={k:lookup(machine,k) for k in order}
    entries=[]
    for seed,bank in BANKS.items():
        row=None
        models={}
        logs={}
        for key in order:
            model,sha,log=training[key]
            folder,name=original(root,seed,key)
            raw,_,_=audit(folder,seed,{key:(name,model)})
            part=raw.pop('models')[key]
            if row is None:
                row=raw
            assert row==raw and row['bank']==bank and part['sha']==sha
            if name==key:
                logs[key]=five_log(machine,key,seed,part,model,log,folder)
            models[key]=part
        entries.append(dict(**row,models=models,logs=logs))
    out=dict(experiment=experiment,machine=machine,order=order,tasks=list(TASKS),
             manifest=BANK_MANIFEST,trials=102400,slots=37530,records=entries,
             training={k:dict(sha=v[1],log=v[2]) for k,v in training.items()},
             totals=summary(entries,order))
    verify(out)
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==5:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4])))
    else:
        assert len(sys.argv)==3
        print(json.dumps(run(root,sys.argv[2]),allow_nan=False,indent=2))
