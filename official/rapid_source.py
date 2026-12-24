"""Release only the two declared landmarks of the 72k four-refit fork."""
import json
from pathlib import Path
import subprocess
import sys

from rapid_build import build,FULL
from rapid_review import build as audit,TRAIN
from reach_parent import validate,BANK
from steady_source import digest,device as standard_device

HERE=Path(__file__).resolve().parent
ARM='growplain'
AGES=(73,76)


def key(a):
    assert type(a) is int and a in AGES
    return f'rapid{a}'


def age(name):
    assert name in [key(a) for a in AGES]
    return int(name[-2:])


def device(name,bank):
    return standard_device(f's76plain{age(name)}',bank)


def release(a,parent,r):
    key(a)
    cfg=validate(parent)
    assert cfg['age']==72000 and parent['source']==ARM
    elapsed=(a-72)*1000
    assert r['code']==TRAIN and r['stem']=='SearchRapidplainS74U4000' and r['age']==1000*a
    assert r['method']==ARM and r['bank']==BANK and r['arm']=='control' and not r['solver_faults']
    assert r['parent']==parent['actor'] and r['ticks']==elapsed*32
    assert r['entropy_on']==elapsed and r['entropy_off']==0
    assert [x['at'] for x in r['changes']]==[s for s in FULL if s<=r['ticks']]
    return dict(sha=r['model']['sha'],**{h:r[h] for h in (
        'age','parent','log','first','initial','pilot','lr','training','entropy_on','entropy_off','changes')})


def read(root,label,probe=False):
    a=age(label)
    pin=Path('rapidgrowplain72v1').resolve()
    folder=Path('audit'+pin.name+'r1').resolve()
    f=HERE/'reachgrowplain72.json'
    raw=f.read_bytes()
    parent=json.loads(raw)
    assert pin.with_suffix('.commit').read_text().strip()==TRAIN
    assert build(HERE.parent,pin,raw,False)==json.loads(pin.with_suffix('.json').read_bytes())
    assert audit(folder,pin,False)==json.loads(folder.with_suffix('.json').read_bytes())
    sys.path[:0]=[str(folder),str(pin)]
    import more_plan,more_transfer
    assert Path(more_plan.__file__).resolve().parent==pin and more_plan.RECEIPT==parent
    assert Path(more_transfer.__file__).resolve().parent==folder
    assert 1000*a in more_plan.AGES and more_plan.SEEDS==(74,75) and more_plan.PILOT==72
    if probe:
        return more_plan.NAME,more_plan.AGES,digest(f)
    path,info=more_transfer.lookup(root,ARM,1000*a)
    item=release(a,parent,info)
    assert path.parents[2].name=='rapid76' and path.name==f'model_{a}000.pt'
    assert digest(path)==item['sha']
    return str(path),dict(**item,receipt=digest(f),release=digest(path.parent/'record.json'))


def source(root,label):
    a=age(label)
    name,rec=json.loads(subprocess.check_output([sys.executable,str(Path(__file__).resolve()),'read',str(root),label]))
    p=Path(name)
    assert p.name==f'model_{a}000.pt' and digest(p)==rec['sha']
    assert rec['age']==a*1000 and rec['receipt']==digest(HERE/'reachgrowplain72.json')
    return p,rec


def job(root,host,label,seed):
    from five_banks import BANKS
    assert host=='original' and seed in BANKS
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(label+t)).exists() for t in ('.json','-summary.json'))
    model,item=source(root,label)
    return folder,model,item['sha'],item['log'],BANKS[seed]


if __name__=='__main__':
    if len(sys.argv)==4:
        assert sys.argv[1] in ('read','probe')
        print(json.dumps(read(Path(sys.argv[2]),sys.argv[3],sys.argv[1]=='probe'),allow_nan=False))
    else:
        assert len(sys.argv)==5
        print(*job(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4])))
