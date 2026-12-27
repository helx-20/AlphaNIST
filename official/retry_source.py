"""Read only H's accepted retry for the four checkpoints after 76k."""
import json
from pathlib import Path
import re
import subprocess
import sys

from focus_source import HERE, REPO, GATE, BANK, digest, milestone
from retry_resume import NAME, PARENT, PLAN, seal
from retry_recheck import build, tail_revision


def key(k,m,a):
    assert type(k) is int and k==76 and m=='riskmean'
    assert type(a) is int and 77<=a<=80
    return f'f80riskretry{a}'


def parse(label):
    match=re.fullmatch(r'f80riskretry(7[7-9]|80)',label)
    assert match
    args=76,'riskmean',int(match.group(1))
    assert label==key(*args)
    return args


def device(label,bank):
    from five_banks import BANKS
    parse(label)
    return [0,0,1,0,1][list(BANKS).index(bank)]


def resolve(k,m):
    assert (k,m)==(76,'riskmean')
    pin=Path(NAME).resolve()
    d=Path('audit'+NAME+'r1').resolve()
    fname=HERE/'riskmeanParent76.json'
    assert digest(fname)==PARENT==digest(pin/'reach.json')
    assert digest(HERE/'FOCUS_RETRY_CN.md')==PLAN
    rec=json.loads(fname.read_bytes())
    assert rec['source']=='growtree' and rec['method']==m and rec['age']==76000
    assert rec['job']=='RenewRiskmeanS74U4000'
    rev=tail_revision(REPO,pin)
    assert seal(REPO,pin,False)==json.loads(pin.with_suffix('.json').read_bytes())
    assert build(d,pin,False)==json.loads(d.with_suffix('.json').read_bytes())
    assert (pin/'sprint.json').read_bytes()==(REPO/GATE).read_bytes()
    return d,pin,rec,rev


def release(a,rec,rev,info,cfg):
    key(76,'riskmean',a)
    assert info['stem']=='RenewRiskretryS76U4000' and info['rule']=='price'
    assert info['limit']==cfg['limit'] and info['fit']==cfg['scorer'] and cfg['train']
    assert info['bank']==BANK and info['code']==rev and info['arm']=='tree'
    assert info['method']=='growtree' and info['parent']==rec['actor'] and info['age']==a*1000
    assert info['ticks']==(a-76)*32000 and not info['solver_faults']
    assert info['entropy_on']==(a-76)*1000 and info['entropy_off']==0
    assert [x['at'] for x in info['changes']]==[t for t in (64000,128000) if t<=info['ticks']]
    return dict(sha=info['model']['sha'],**{h:info[h] for h in (
        'age','parent','log','first','initial','pilot','lr','training','entropy_on','entropy_off',
        'changes','rule','fit','center','limit','actions')})


def read(root,label,probe=False):
    k,m,a=parse(label)
    folder,pin,rec,rev=resolve(k,m)
    receipt,name,ages,result=milestone(root,folder,pin,a*1000,probe)
    assert receipt==rec and a*1000 in ages
    if probe:
        assert not result
        return name,tuple(ages),PARENT
    path,info=result
    path=Path(path)
    assert path.name==f'model_{a}000.pt' and path.parents[2].name=='renew80riskretry'
    item=release(a,rec,rev,info,json.loads((REPO/GATE).read_bytes()))
    assert digest(path)==item['sha']
    return str(path),dict(**item,receipt=PARENT,release=digest(path.parent/'record.json'),gate=digest(REPO/GATE))


def source(root,label):
    k,m,a=parse(label)
    cmd=[sys.executable,str(Path(__file__).resolve()),'read',str(root),label]
    name,out=json.loads(subprocess.check_output(cmd))
    path=Path(name)
    assert path.name==f'model_{a}000.pt' and digest(path)==out['sha']
    assert out['age']==a*1000 and out['receipt']==PARENT and out['gate']==digest(REPO/GATE)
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
