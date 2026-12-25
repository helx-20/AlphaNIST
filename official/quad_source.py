"""Expose only the four-worker GP72 control at their registered four checkpoints."""
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import re
import subprocess
import sys

from reach_parent import validate,BANK
from quad_review import TRAIN

ARMS={'quad':'growplain'}
HERE=Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def key(k,m,a):
    assert type(a) is int and type(k) is int and m in ARMS and k==72 and k<a<=76
    return f'n76{m}{a}'


def parse(label):
    match=re.fullmatch(r'n76(quad)(7[3-6])',label)
    assert match
    m,a=match.groups()
    assert m in ARMS and key(72,m,int(a))==label
    return 72,m,int(a)


def device(label,bank):
    from five_banks import BANKS
    parse(label)
    return [0,0,1,0,1][list(BANKS).index(bank)]


def resolve(k,m):
    from quad_build import build
    from quad_review import build as audit
    assert k==72 and m in ARMS
    pin=Path('quad76v2').resolve()
    folder=Path('audit'+pin.name+'r1').resolve()
    file=HERE/'reachgrowplain72.json'
    parent=json.loads(file.read_bytes())
    validate(parent)
    assert parent['age']==72000 and parent['source']=='growplain'
    assert pin.with_suffix('.commit').read_text().strip()==TRAIN
    assert build(HERE.parent,pin,False)==json.loads(pin.with_suffix('.json').read_bytes())
    assert audit(folder,pin,False)==json.loads(folder.with_suffix('.json').read_bytes())
    return folder,pin,parent,digest(file)


def exact_mark(prefix,info):
    """The integrity check waits out unfinished episodes. Exclude those later updates here."""
    from quad_check import inspect
    assert digest(prefix)==info['log']
    lines=prefix.read_text().splitlines()
    n=info['age']-72000
    assert n in (1000,2000,3000,4000) and info['ticks']==n*32
    seal=info['verified_at']
    limit=info['ticks']
    # The last checkpoint drains in-flight episodes one simulator step at a
    # time. Earlier ones are checked only before the next optimizer update.
    if n==4000:
        assert limit<=seal<=limit+350
        assert len([s for s in lines if s.startswith('TRAIN_END ')])==1
        assert lines[-2].startswith(f'TRAIN_END {limit} ')
    else:
        assert limit<=seal<=limit+352 and seal%32==0
        assert not any(s.startswith('TRAIN_END ') for s in lines)
    seen=(seal//32-1) if n<4000 else n
    assert n<=seen<=min(4000,n+10)
    assert lines[-1].split()[-2:]==[str(info['ticks']),str(seal)]
    rates=[]
    for rank in (74,75,76,77):
        rows=[r.split() for r in lines if r.startswith(f'POOL_UPDATE {rank} ')]
        assert [int(r[2]) for r in rows]==list(range(1,seen+1))
        rates.append([float(r[4]) for r in rows])
    first=float(next(r for r in lines if r.startswith('AUDIT 32 ')).split(' lr ')[1])
    assert inspect(lines,seen,first,rates)==info['quad']
    assert rates[0][n-1]==info['lr']
    cut=[s for s in lines if not s.startswith('FOUR_ADAPT ') or int(s.split()[1])<=n]
    out=inspect(cut,n,first,[r[:n] for r in rates])
    assert out['observations']==13369475072+n*524288
    assert n!=seen or out==info['quad']
    return dict(info,quad=out)


def release(k,m,a,record,info):
    key(k,m,a)
    age=a*1000
    assert validate(record)['age']==72000 and record['source']=='growplain'
    assert info['stem']=="QuadGrowplainS74U4000"
    q=info['quad']
    assert q['ranks']==4 and q['updates']==age-72000 and q['steps']==q['updates']*524288
    assert q['inner']==q['updates']*20 and q['gradient_checks']==160
    assert len(info['actions'])==len(info['first'])==len(info['initial'])==4
    assert info['bank']==BANK and info['code']==TRAIN and info['arm']=='control'
    assert info['method']=='growplain' and info['parent']==record['actor'] and info['age']==age
    assert info['ticks']==(age-72000)*32 and not info['solver_faults']
    assert info['entropy_on']==(age-72000) and info['entropy_off']==0
    assert [x['at'] for x in info['changes']]==[t for t in (64000,128000) if t<=info['ticks']]
    return dict(sha=info['model']['sha'],**{h:info[h] for h in (
        'age','parent','log','first','initial','pilot','lr','training','entropy_on','entropy_off',
        'changes','quad','actions')})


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
    assert path.name==f'model_{a}000.pt' and path.parents[2].name=='quad76'
    item=release(k,m,a,parent,exact_mark(path.parent/'prefix.log',info))
    item['verified_prefix']=dict(tick=info['verified_at'],updates=info['quad']['updates'])
    assert digest(path)==item['sha']
    return str(path),dict(**item,receipt=h,release=digest(path.parent/'record.json'))


def source(root,label):
    k,m,a=parse(label)
    cmd=[sys.executable,str(Path(__file__).resolve()),'read',str(root),label]
    name,out=json.loads(subprocess.check_output(cmd))
    path=Path(name)
    assert path.name==f'model_{a}000.pt' and digest(path)==out['sha']
    assert out['age']==a*1000 and out['receipt']==digest(HERE/'reachgrowplain72.json')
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
