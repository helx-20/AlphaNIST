"""Expose only the 77–80k net-benefit fork continuation of the audited 76k parent."""
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import re
import subprocess
import sys

from price_parent import validate,BANK
from price_review import TRAIN

ARMS={'price':'growtree'}
HERE=Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def key(k,m,a):
    assert type(a) is int and type(k) is int and m in ARMS and k==76 and k<a<=80
    return f'n80{m}{a}'


def parse(label):
    match=re.fullmatch(r'n80(price)(7[7-9]|80)',label)
    assert match
    m,a=match.groups()
    assert m in ARMS and key(76,m,int(a))==label
    return 76,m,int(a)


def device(label,bank):
    from five_banks import BANKS
    parse(label)
    return [0,0,1,0,1][list(BANKS).index(bank)]


def resolve(k,m):
    from price_resume import build
    from price_review import build as audit
    assert k==76 and m in ARMS
    pin=Path(f'renew80{m}v1').resolve()
    folder=Path('audit'+pin.name+'r2').resolve()
    file=HERE/'priceParent76.json'
    parent=json.loads(file.read_bytes())
    validate(parent)
    assert parent['age']==76000 and parent['source']=='growtree'
    assert pin.with_suffix('.commit').read_text().strip()==TRAIN
    assert build(HERE.parent,pin,False)==json.loads(pin.with_suffix('.json').read_bytes())
    assert audit(folder,pin,False)==json.loads(folder.with_suffix('.json').read_bytes())
    return folder,pin,parent,digest(file)


def release(k,m,a,record,info):
    key(k,m,a)
    age=a*1000
    assert validate(record)['age']==76000 and record['source']=='growtree'
    assert info['stem']==f"Renew{m.capitalize()}S76U4000" and info['rule']==m and info['limit']==20
    assert info['bank']==BANK and info['code']==TRAIN and info['arm']=='tree'
    assert info['method']=='growtree' and info['parent']==record['actor'] and info['age']==age
    assert info['ticks']==(age-76000)*32 and not info['solver_faults']
    assert info['entropy_on']==(age-76000) and info['entropy_off']==0
    assert [x['at'] for x in info['changes']]==[t for t in (64000,128000) if t<=info['ticks']]
    return dict(sha=info['model']['sha'],**{h:info[h] for h in (
        'age','parent','log','first','initial','pilot','lr','training','entropy_on','entropy_off',
        'changes','rule','fit','center','limit','actions')})


def read(root,label,probe=False):
    """Use one interpreter per parent. Each verifier imports its own copy of the runtime."""
    k,m,a=parse(label)
    folder,pin,parent,h=resolve(k,m)
    sys.path[:0]=[str(folder),str(pin)]
    family='more'
    transfer=import_module(family+'_transfer')
    plan=import_module(family+'_plan')
    assert Path(transfer.__file__).resolve().parent==folder and Path(plan.__file__).resolve().parent==pin
    assert plan.RECEIPT==parent and a*1000 in plan.AGES
    if probe:
        return plan.NAME,plan.AGES,h
    path,info=transfer.lookup(root,ARMS[m],a*1000)
    assert path.name==f'model_{a}000.pt' and path.parents[2].name==f'renew80{m}'
    item=release(k,m,a,parent,info)
    assert digest(path)==item['sha']
    return str(path),dict(**item,receipt=h,release=digest(path.parent/'record.json'))


def source(root,label):
    k,m,a=parse(label)
    cmd=[sys.executable,str(Path(__file__).resolve()),'read',str(root),label]
    name,out=json.loads(subprocess.check_output(cmd))
    path=Path(name)
    assert path.name==f'model_{a}000.pt' and digest(path)==out['sha']
    assert out['age']==a*1000 and out['receipt']==digest(HERE/'priceParent76.json')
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
