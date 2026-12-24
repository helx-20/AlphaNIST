"""Evaluate repeated 4k extensions without conflating the open and cooled policies at the same age."""
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import re
import subprocess
import sys

from reach_parent import validate,phase,BANK
from reach_review import TRAIN

ARMS={'plain':'growplain','tree':'growtree','flat':'flatplain'}
HERE=Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def key(k,m,a):
    assert m in ARMS and type(a) is int and k<a<=k+5
    phase(k)
    return f'r{k+5}{m}{a}'


def parse(label):
    match=re.fullmatch(r'r(\d+)(plain|tree|flat)(\d+)',label)
    assert match
    end,m,age=match.groups()
    k,a=int(end)-5,int(age)
    assert key(k,m,a)==label
    return k,m,a


def device(label,bank):
    from five_banks import BANKS
    _,m,_=parse(label)
    i=list(BANKS).index(bank)
    return (i-1)%2 if i else int(m!='plain')


def resolve(k,m):
    # Both builds are reproducible from a single checked-in receipt for this parent.
    from reach_build import build
    from reach_review import build as audit
    arm=ARMS[m]
    pin=Path(f'reach{arm}{k}v1').resolve()
    folder=Path('audit'+pin.name+'r1').resolve()
    file=HERE/f'reach{arm}{k}.json'
    doc=file.read_bytes()
    parent=json.loads(doc)
    validate(parent)
    assert parent['age']==k*1000 and parent['source']==arm
    assert pin.with_suffix('.commit').read_text().strip()==TRAIN
    assert build(HERE.parent,pin,doc,False)==json.loads(pin.with_suffix('.json').read_bytes())
    assert audit(folder,pin,False)==json.loads(folder.with_suffix('.json').read_bytes())
    return folder,pin,parent,digest(file)


def release(k,m,a,record,info):
    key(k,m,a)
    base=k*1000
    age=a*1000
    config=validate(record)
    assert config['age']==base and record['source']==ARMS[m]
    assert info['stem']==f"Search{ARMS[m].capitalize()}S{config['first']}U5000"
    assert info['bank']==BANK and info['code']==TRAIN
    assert info['method']==ARMS[m] and info['parent']==record['actor'] and info['age']==age
    assert info['ticks']==(age-base)*32 and not info['solver_faults']
    assert info['arm']==('tree' if m=='tree' else 'control')
    assert info['entropy_on']==min(age-base,4000) and info['entropy_off']==max(age-base-4000,0)
    if m=='flat':
        assert info['table']==record['table'] and info['ratio']==record['ratio']
        extra=('table','ratio')
    else:
        assert [x['at'] for x in info['changes']]==[t for t in (64000,128000) if t<=info['ticks']]
        extra=('changes',)
    return dict(sha=info['model']['sha'],
                **{h:info[h] for h in ('age','parent','log','first','initial','pilot','lr',
                                      'training','entropy_on','entropy_off',*extra)})


def read(root,label,probe=False):
    """Use one interpreter per parent. Each verifier imports its own copy of the runtime."""
    k,m,a=parse(label)
    folder,pin,parent,h=resolve(k,m)
    sys.path[:0]=[str(folder),str(pin)]
    family='wider' if m=='flat' else 'more'
    transfer=import_module(family+'_transfer')
    plan=import_module(family+'_plan')
    assert Path(transfer.__file__).resolve().parent==folder and Path(plan.__file__).resolve().parent==pin
    assert plan.RECEIPT==parent and a*1000 in plan.AGES
    if probe:
        return plan.NAME,plan.AGES,h
    path,info=transfer.lookup(root,ARMS[m],a*1000)
    assert path.name==f'model_{a}000.pt' and path.parents[2].name==f'reach{k+5}'
    item=release(k,m,a,parent,info)
    assert digest(path)==item['sha']
    return str(path),dict(**item,receipt=h,release=digest(path.parent/'record.json'))


def source(root,label):
    k,m,a=parse(label)
    cmd=[sys.executable,str(Path(__file__).resolve()),'read',str(root),label]
    name,out=json.loads(subprocess.check_output(cmd))
    path=Path(name)
    assert path.name==f'model_{a}000.pt' and digest(path)==out['sha']
    assert out['age']==a*1000 and out['receipt']==digest(HERE/f'reach{ARMS[m]}{k}.json')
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
