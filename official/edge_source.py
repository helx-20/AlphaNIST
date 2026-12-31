"""Only the two registered recovery boundary extensions, holding the training source fixed."""
from importlib import import_module
from road_parent import validate,BANK,law
import edge_build as bags
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ARMS=('wideback','oneback')
RECEIPT='8f2d685a75b8c729689866c34d87da70f8aabef94294789108eb2cc8df5e8e24'
AGES=(113,114,115,116)
BASE=112
VERSION='5e066491e69be4e04c34c1989f20fe8777b3b72b'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def key(k,m,a):
    assert type(k) is int and k==BASE and m in ARMS and type(a) is int and a in AGES
    return f'h116{m}{a}'


def parse(label):
    match=re.fullmatch(r'h116(wideback|oneback)(11[3-6])',label)
    assert match
    m,a=match[1],int(match[2])
    assert key(BASE,m,a)==label
    return BASE,m,a


def device(label,bank):
    from five_banks import BANKS
    parse(label)
    return (0,0,1,0,1)[list(BANKS).index(bank)]


def resolve(k,m):
    assert m in ARMS and k==BASE
    source,folder='road117stepwise112.json','road116'+m+'v1'
    pin=Path(folder).resolve()
    proof=Path('audit'+folder+'r1').resolve()
    rev=pin.with_suffix('.commit').read_text().strip()
    meta=json.loads(pin.with_suffix('.json').read_bytes())
    assert rev==VERSION and digest(HERE/source)==RECEIPT
    assert meta==json.loads(json.dumps(bags.build(m,k,rev,False),allow_nan=False))
    doc=HERE/source
    record=json.loads(doc.read_bytes())
    assert (pin/'reach.json').read_bytes()==doc.read_bytes()
    assert record['dataset']=='stepwise' and record['age']==k*1000 and record['law']==law('stepwise')
    return proof,pin,record,digest(doc),rev


def release(k,m,a,record,info,rev):
    key(k,m,a)
    base=k*1000
    age=a*1000
    config=validate(record)
    assert record['dataset']=='stepwise' and config['age']==base
    assert info['stem']==f"{m.capitalize()}GrowplainS{config['first']}U4000"
    assert info['bank']==BANK and info['code']==rev
    assert info['method']=='growplain' and info['parent']==record['actor'] and info['age']==age
    assert info['ticks']==(age-base)*32 and not info['solver_faults']
    assert info['arm']=='control'
    assert info['entropy_on']==(age-base) and info['entropy_off']==0
    assert [x['at'] for x in info['changes']]==[t for t in (64000,128000) if t<=info['ticks']]
    return dict(sha=info['model']['sha'],dataset=m,code=rev,copies=record['law']['copies'],recovery=True,clock=m,
                initial_lr=record['lr'],initial_risk=record['risk'],initial_table=record['table'],
                **{h:info[h] for h in ('age','parent','log','first','initial','pilot','lr',
                                      'training','entropy_on','entropy_off','changes')})


def read(root,label,probe=False):
    """One subprocess per target so that the training modules are those of that target."""
    k,m,a=parse(label)
    folder,pin,parent,h,rev=resolve(k,m)
    sys.path[:0]=[str(folder),str(pin)]
    transfer=import_module('more_transfer')
    plan=import_module('more_plan')
    assert Path(transfer.__file__).resolve().parent==folder and Path(plan.__file__).resolve().parent==pin
    assert plan.RECEIPT==parent and a*1000 in plan.AGES
    if probe:
        return plan.NAME,plan.AGES,h,rev
    path,info=transfer.lookup(root,'growplain',a*1000)
    assert path.name==f'model_{a}000.pt' and path.parents[2].name==f'road{k+4}{m}'
    item=release(k,m,a,parent,info,rev)
    assert digest(path)==item['sha']
    assert info['pilot']==digest(HERE/(info['stem'][:-4]+'36.json'))
    return str(path),dict(**item,receipt=h,release=digest(path.parent/'record.json'))


def source(root,label):
    k,m,a=parse(label)
    cmd=[sys.executable,str(Path(__file__).resolve()),'read',str(root),label]
    name,out=json.loads(subprocess.check_output(cmd))
    path=Path(name)
    assert path.name==f'model_{a}000.pt' and digest(path)==out['sha']
    assert out['age']==a*1000 and out['receipt']==RECEIPT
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
