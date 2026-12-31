"""Unchanged five-bank interface for W and the matched R control with four candidate rollouts."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ARMS=('bendw','bendr')
RECEIPT='8f2d685a75b8c729689866c34d87da70f8aabef94294789108eb2cc8df5e8e24'
AGES=(113,114,115,116)
BASE=112
VERSION='fd80eb52ae243386d6df9134dcb1dfdac0bf43ba'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def key(k,m,a):
    assert type(k) is int and k==BASE and m in ARMS and type(a) is int and a in AGES
    return f'b116{m}{a}'


def parse(label):
    match=re.fullmatch(r'b116(bendw|bendr)(11[3-6])',label)
    assert match
    m,a=match[1],int(match[2])
    assert key(BASE,m,a)==label
    return BASE,m,a


def device(label,bank):
    from five_banks import BANKS
    parse(label)
    return (0,0,1,0,1)[list(BANKS).index(bank)]


def resolve(k,m):
    from bend_build import build
    name='bend116'+m+'v1'
    pin=Path(name).resolve()
    q=Path('audit'+name+'r1').resolve()
    rev=pin.with_suffix('.commit').read_text().strip()
    assert rev==VERSION and k==BASE and m in ARMS
    assert build(m,k,rev,'check')==json.loads(pin.with_suffix('.json').read_bytes())
    subprocess.run(['sha256sum','--quiet','-c',str(pin.with_suffix('.sha'))],check=True)
    sys.path[:0]=list(map(str,[q,pin]))
    import wpick_transfer as transfer,wpick_state as state,more_plan as plan,search_trial,light_report
    assert all(Path(z.__file__).resolve().parent==pin for z in (plan,search_trial,light_report))
    assert all(Path(z.__file__).resolve().parent==q for z in (transfer,state))
    assert state.TRAIN==rev and state.AGES==tuple(a*1000 for a in AGES)
    f=HERE/'road117stepwise112.json'
    assert digest(f)==RECEIPT and plan.NAME=='growplain' and plan.RECEIPT==json.loads(f.read_bytes())
    assert plan.RECEIPT['age']==112000 and plan.RECEIPT['dataset']=='stepwise'
    assert state.SEEDS==plan.SEEDS==(94,95)
    return transfer,plan.RECEIPT,rev


def read(root,label,probe=False):
    k,m,a=parse(label)
    transfer,parent,REV=resolve(k,m)
    if probe:
        return m,transfer.AGES,REV
    path,info=transfer.lookup(root,m,a*1000)
    assert path.parents[2].name=='bend116' and path.parent.name==m+'_five_4096_0'
    assert info['stem']==m.capitalize()+'GrowplainS94U4000'
    assert info['method']==m and info['code']==REV and info['arm']=='control'
    assert info['parent']==parent['actor'] and info['entropy_on']==(a-k)*1000 and info['entropy_off']==0
    assert info['age']==a*1000 and info['ticks']==128*(a-k)*1000 and info['solver_faults']==0
    assert [x['at'] for x in info['changes']]==[x for x in (256000,512000) if x<=info["ticks"]]
    pilot=HERE/(info['stem'][:-4]+'36.json')
    pre=json.loads(pilot.read_bytes())
    assert info['pilot']==digest(pilot) and pre['total']['steps']==4*36*262144
    assert pre['method']==m and pre['total']['selected']==36*262144 and pre['updates']==36
    sys.modules.pop('pick_bracket',None)
    import pick_bracket
    assert Path(pick_bracket.__file__).resolve().parent==Path("auditbend116"+m+"v1r1").resolve()
    from pick_bracket import evidence
    assert pre['rng_base']==evidence(pre,94,HERE)
    evidence(info,94,HERE)
    assert pre['parent']==parent['actor'] and pre['code']==REV and pre['solver_faults']==0
    out={key:info[key] for key in ('age','parent','code','log','first','initial','pilot','lr',
                                    'training','entropy_on','entropy_off','changes')}
    out.update(dataset=m,initial_lr=parent['lr'],initial_table=parent['table'],initial_risk=parent['risk'],sha=info['model']['sha'],receipt=RECEIPT,
               release=digest(path.parent/'record.json'))
    assert digest(path)==out['sha']
    return str(path),out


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
    assert host=='original' and seed in BANKS and parse(label)[1] in ARMS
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
