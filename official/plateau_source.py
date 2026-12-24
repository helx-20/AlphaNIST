"""Release only audited 1,000-step entropy-free finishes. Open training uses separate labels."""
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import json
import re
import sys
import subprocess

from reach_parent import phase,validate
from steady_source import digest

TRAIN='e1e7c2b849a8d36ea6a7858d0a496e95a4fb9713'
HERE=Path(__file__).resolve().parent


def parse(label):
    m=re.fullmatch('close([1-9][0-9]+)',label)
    assert m
    k=int(m.group(1))-1
    assert k>=76 and phase(k)['age']==k*1000
    return k


def device(label,bank):
    from five_banks import BANKS
    parse(label)
    return (0,0,1,0,1)[list(BANKS).index(bank)]


def verify(k,record,info):
    cfg=validate(record)
    assert cfg['age']==1000*k and record['source']=='growplain'
    assert info['stem']==f"SearchGrowplainS{cfg['first']}U1000"
    assert info['code']==TRAIN and info['method']=='growplain'
    assert info['age']==(k+1)*1000 and info['start']==record['actor']
    assert info['table']==record['table'] and info['sha']!=record['actor']
    assert len(info['initial'])==len(info['first'])==2
    assert all(re.fullmatch('[a-f0-9]{64}',info[key]) for key in ('sha','log','audit','pilot'))


def read(root,label,probe=False):
    from plateau_build import build
    k=parse(label)
    pin=Path(f'plateau{k+1}v1').resolve()
    file=HERE/f'reachgrowplain{k}.json'
    doc=file.read_bytes()
    parent=json.loads(doc)
    assert pin.with_suffix('.commit').read_text().strip()==TRAIN
    assert build(HERE.parent,pin,doc,TRAIN,False)==json.loads(pin.with_suffix('.json').read_bytes())
    sys.path.insert(0,str(pin))
    release=import_module('cool_release')
    plan=import_module('more_plan')
    assert Path(release.__file__).resolve().parent==pin and Path(plan.__file__).resolve().parent==pin
    assert plan.RECEIPT==parent and plan.AGES==((k+1)*1000,)
    if probe:
        return plan.NAME,plan.AGES,digest(file)
    path,out=release.inspect(release.location(root,label),label)
    verify(k,parent,out)
    detail=path.parent/'training.json'
    assert digest(detail)==out['audit']==digest(HERE/(out['stem']+'.json'))
    audit=json.loads(detail.read_bytes())
    assert (audit['entropy'],audit['updates'],audit['solver_faults'])==(0.,1000,0)
    assert audit['pilot']==digest(HERE/(release.spec(label,40)[0]+'.json'))
    assert audit['reference']['ratio']==parent['ratio'] and audit['reference']['risk']==parent['risk']
    assert path.name==f'model_{k+1}000.pt' and digest(path)==out['sha']
    return str(path),dict(**out,parent=out['start'],receipt=digest(file),entropy_on=0,entropy_off=1000)


def source(root,label):
    k=parse(label)
    cmd=[sys.executable,str(Path(__file__).resolve()),'read',str(root),label]
    name,out=json.loads(subprocess.check_output(cmd))
    path=Path(name)
    assert path.name==f'model_{k+1}000.pt' and digest(path)==out['sha']
    assert out['age']==(k+1)*1000 and out['receipt']==digest(HERE/f'reachgrowplain{k}.json')
    return path,out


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
