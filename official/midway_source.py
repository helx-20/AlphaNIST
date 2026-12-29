"""Resolve data-only checkpoint identities. Halfway recovery for short failures and card-matched old controls."""
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import re
import subprocess
import sys

from reach_parent import validate,phase,BANK
from reach_review import OPEN_TRAIN as TRAIN

import half_build as bags
DIGEST=bags.BAGS['mildbag']

ARMS={k:'growplain' for k in bags.ARMS}
REV='24aa0ee5e6af1e8e2a9fd59a66dd03cdc98e6553'
HERE=Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def key(k,m,a):
    assert m in ARMS and type(a) is int and type(k) is int and k==84 and k<a<=k+4
    phase(k)
    return f'w{k+4}{m}{a}'


def parse(label):
    match=re.fullmatch(r'w(88)(shorthalf|shortboth)(8[5-8])',label)
    assert match
    end,m,age=match.groups()
    k,a=int(end)-4,int(age)
    assert key(k,m,a)==label
    return k,m,a


def device(label,bank):
    from five_banks import BANKS
    _,m,_=parse(label)
    i=list(BANKS).index(bank)
    return 1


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
    if m in bags.ARMS:
        train,check=bags.files(m,REV)
        pin=Path(f'bag88{m}v1').resolve()
        folder=Path('audit'+pin.name+'r1').resolve()
        assert pin.with_suffix('.commit').read_text().strip()==REV
        hdr=json.loads(pin.with_suffix('.json').read_bytes())
        assert hdr==dict(tag=m,rev=REV,base=bags.BASE,bag='mildbag',wide=bags.ARMS[m],
                         train=bags.write(pin,train,False),audit=bags.write(folder,check,False))
    return folder,pin,parent,digest(file)


def release(k,m,a,record,info):
    key(k,m,a)
    base=k*1000
    age=a*1000
    config=validate(record)
    assert config['age']==base and record['source']==ARMS[m]
    family=m.capitalize()
    assert info['stem']==f"{family}{ARMS[m].capitalize()}S{config['first']}U4000"
    assert info['bank']==BANK and info['code']==REV
    assert info['method']==ARMS[m] and info['parent']==record['actor'] and info['age']==age
    assert info['ticks']==(age-base)*32 and not info['solver_faults']
    assert info['arm']=='control'
    assert info['entropy_on']==(age-base) and info['entropy_off']==0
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
    family='more'
    transfer=import_module(family+'_transfer')
    plan=import_module(family+'_plan')
    assert Path(transfer.__file__).resolve().parent==folder and Path(plan.__file__).resolve().parent==pin
    assert plan.RECEIPT==parent and a*1000 in plan.AGES
    if probe:
        return plan.NAME,plan.AGES,h
    path,info=transfer.lookup(root,ARMS[m],a*1000)
    assert path.name==f'model_{a}000.pt' and path.parents[2].name=='bag88'+m
    item=release(k,m,a,parent,info)
    assert digest(path)==item['sha']
    assert info['pilot']==digest(HERE/(info['stem'][:-4]+'36.json'))
    item.update(dataset='mildbag',copies=DIGEST,recovery=True,assignment=m,code=info['code'])
    return str(path),dict(**item,receipt=h,release=digest(path.parent/'record.json'))


def source(root,label):
    k,m,a=parse(label)
    cmd=[sys.executable,str(Path(__file__).resolve()),'read',str(root),label]
    name,out=json.loads(subprocess.check_output(cmd))
    path=Path(name)
    assert path.name==f'model_{a}000.pt' and digest(path)==out['sha']
    assert out['age']==a*1000 and out['receipt']==digest(HERE/f'reach{ARMS[m]}{k}.json')
    return path,out


CHECK={'halfplain':'P','halfback':'MR'}


def control(root,label,seed):
    import hundred_panel as panel
    match=re.fullmatch(r'w88(halfplain|halfback)(8[5-8])',label)
    assert match
    stem,age=match.groups()
    name,api=panel.at(int(age),CHECK[stem])
    assert api.device(name,seed)==0
    model,item=api.source(root,name)
    prior=panel.report('hundredPoint'+age+'.json')
    assert item==prior['training'][name]
    return model,item


def evaluation(a,code,seed):
    import hundred_panel as panel
    if code in CHECK.values():
        name,api=panel.at(a,code)
        if api.device(name,seed)==1:
            return name
        return 'w88'+next(m for m,k in CHECK.items() if k==code)+str(a)
    name=key(84,{'E':'shorthalf','Z':'shortboth'}[code],a)
    assert device(name,seed)==1
    return name


def job(root,host,label,seed):
    from five_banks import BANKS
    assert host=='original' and seed in BANKS
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(label+t)).exists() for t in ('.json','-summary.json'))
    model,item=control(root,label,seed) if label[3:-2] in CHECK else source(root,label)
    return folder,model,item['sha'],item['log'],BANKS[seed]


if __name__=='__main__':
    if len(sys.argv)==4:
        assert sys.argv[1] in ('read','probe')
        print(json.dumps(read(Path(sys.argv[2]),sys.argv[3],sys.argv[1]=='probe'),allow_nan=False))
    else:
        assert len(sys.argv)==5
        print(*job(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4])))
