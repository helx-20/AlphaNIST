"""Resolve data-only checkpoint identities. Matched C and CR continuations on the contact-weighted training table."""
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import re
import subprocess
import sys

from force_post_parent import validate, BANK, DATA
import force_post_build as bags

ARMS={k:'growplain' for k in bags.ARMS}

HERE=Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def commit(m):
    assert m in ARMS
    rev=Path(f'twin92{m}v1.commit').read_text().strip()
    assert re.fullmatch('[0-9a-f]{40}',rev)
    assert subprocess.check_output(['git','-C',str(HERE),'show',rev+':official/force_post_source.py'])==Path(__file__).read_bytes()
    return rev


def key(k,m,a):
    assert m in ARMS and type(a) is int and type(k) is int and k==88 and k<a<=k+4
    return f'w{k+4}{m}{a}'


def parse(label):
    match=re.fullmatch(r'w(92)(forcefresh|forcestay)(89|9[0-2])',label)
    assert match
    end,m,age=match.groups()
    k,a=int(end)-4,int(age)
    assert key(k,m,a)==label
    return k,m,a


def device(label,bank):
    from five_banks import BANKS
    _,m,_=parse(label)
    i=list(BANKS).index(bank)
    return (0,0,1,0,1)[i]


def resolve(k,m):
    key(k,m,k+1)
    tag,use=bags.ARMS[m]
    file=HERE/f'next97{tag}88.json'
    parent=json.loads(file.read_bytes())
    validate(parent)
    assert parent['age']==k*1000 and parent['source']==ARMS[m] and parent['dataset']==tag
    rev=commit(m)
    train,check=bags.files(m,rev)
    pin=Path(f'twin92{m}v1').resolve()
    folder=Path('audit'+pin.name+'r1').resolve()
    assert pin.with_suffix('.commit').read_text().strip()==rev
    hdr=json.loads(pin.with_suffix('.json').read_bytes())
    assert hdr==dict(tag=m,rev=rev,origin=bags.RELEASE,gate=bags.gate(HERE),
                     train=bags.write(pin,train,False),audit=bags.write(folder,check,False))
    assert (pin/'reach.json').read_bytes()==file.read_bytes()
    assert ('return_index.py' in train)==('return_state.py' in train)==use
    return folder,pin,parent,digest(file)


def release(k,m,a,record,info):
    key(k,m,a)
    base=k*1000
    age=a*1000
    config=validate(record)
    assert record["dataset"]==bags.ARMS[m][0]
    assert config['age']==base and record['source']==ARMS[m]
    family=m.capitalize()
    assert info['stem']==f"{family}{ARMS[m].capitalize()}S{config['first']}U4000"
    assert info['bank']==BANK and info['code']==commit(m)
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
    assert path.name==f'model_{a}000.pt' and path.parents[2].name=='twin92'+m
    item=release(k,m,a,parent,info)
    assert digest(path)==item['sha']
    assert info['pilot']==digest(HERE/(info['stem'][:-4]+'36.json'))
    origin,restart=bags.ARMS[m]
    item.update(dataset=m,copies=DATA,origin=origin,recovery=restart,code=info['code'],
                initial_lr=parent['lr'],initial_risk=parent['risk'],initial_table=parent['table'])
    return str(path),dict(**item,receipt=h,release=digest(path.parent/'record.json'))


def source(root,label):
    k,m,a=parse(label)
    cmd=[sys.executable,str(Path(__file__).resolve()),'read',str(root),label]
    name,out=json.loads(subprocess.check_output(cmd))
    path=Path(name)
    assert path.name==f'model_{a}000.pt' and digest(path)==out['sha']
    assert out['age']==a*1000 and out['receipt']==digest(HERE/f'next97{bags.ARMS[m][0]}88.json')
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
