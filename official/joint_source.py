"""Unchanged five-bank interface for two continuation cohorts with four candidate rollouts."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
import packet_source as prior

ARMS=(*prior.ARMS,'deepbag','dbalance','dshuffle')
REV='24df5e093dadc55cea08c99343030d8e3e832ab4'
SEALS={'dbalance':'8b8a544ffa4b711b42a70829586cb9b9b0b26ce94bd968804a5e5ab1e8a3d137',
       'dshuffle':'cfc49c16182f7bde9214c67748000da4976094f336f894209f6bdf6306760773'}
DENSE='3be89f166559068d3812287e627562a21b15664363097e6bac4682023100645d'
D_RECEIPT='b9f75a7ea11376fe6b8d7adc999f34c6f0e2e02df5db5485b1c08f8bf05dab15'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def key(k,m,a):
    assert type(k) is int and k==84 and m in ARMS and type(a) is int and a in (85,86)
    if m in prior.ARMS:
        return prior.key(k,m,a)
    return f'w88deepbag{a}' if m=='deepbag' else f'b86{m}{a}'


def parse(label):
    match=re.fullmatch(r'(w88plain|b86formed|b86mixed|w88deepbag|b86dbalance|b86dshuffle)(8[56])',label)
    assert match
    m,a=match.group(1)[3:],int(match.group(2))
    assert key(84,m,a)==label
    return 84,m,a


def device(label,bank):
    from five_banks import BANKS
    parse(label)
    return (0,0,1,0,1)[list(BANKS).index(bank)]


def resolve(m):
    assert m in SEALS
    q=Path('packet86'+m+'v1proof').resolve()
    pin=Path('packet86'+m+'v1').resolve()
    audit=Path('auditreachgrowplain84v1r1').resolve()
    assert digest(pin.with_suffix('.sha'))==SEALS[m]
    assert pin.with_suffix('.commit').read_text().strip()==REV
    subprocess.run(['sha256sum','--quiet','-c',str(pin.with_suffix('.sha'))],check=True)
    assert digest(pin/'starts.json')==DENSE
    sys.path[:0]=list(map(str,[q,pin,audit]))
    import packet_transfer as transfer, packet_state as state
    import more_plan as plan,search_trial,light_report
    assert all(Path(mod.__file__).resolve().parent==pin for mod in (plan,search_trial,light_report))
    assert all(Path(mod.__file__).resolve().parent==q for mod in (transfer,state))
    assert state.TRAIN==REV and state.AGES==(85000,86000)
    assert plan.NAME=='growplain' and plan.RECEIPT==json.loads((HERE/'reachgrowplain84.json').read_bytes())
    assert plan.PARENTS['growplain']['table']=='0a27bc6136f3f12bb8d210e9a23fe91888249f16773c45c5966469c6597695d8'
    return transfer,plan.RECEIPT


def read(root,label,probe=False):
    k,m,a=parse(label)
    if m in prior.ARMS:
        return prior.read(root,label,probe)
    if m=='deepbag':
        import dense_source as dense
        return dense.read(root,label,probe)
    transfer,parent=resolve(m)
    if probe:
        return m,transfer.AGES,REV
    path,info=transfer.lookup(root,m,a*1000)
    assert path.parents[2].name=='packet86' and path.parent.name==m+'_five_4096_0'
    assert info['stem']==m.capitalize()+'GrowplainS80U2000'
    assert info['method']==m and info['code']==REV and info['arm']=='control'
    assert info['parent']==parent['actor'] and info['entropy_on']==(a-k)*1000 and info['entropy_off']==0
    assert info['age']==a*1000 and info['ticks']==128*(a-k)*1000 and info['solver_faults']==0
    assert [x['at'] for x in info['changes']]==([256000] if a==86 else [])
    pilot=HERE/(info['stem'][:-4]+'36.json')
    pre=json.loads((HERE/'JointPair86U36.json').read_bytes())
    assert info['pilot']==digest(pilot)==pre['receipts'][m] and pre['sampled_steps']==4*36*262144
    assert pre['deepbag']==D_RECEIPT
    assert pre['parent']==parent['actor'] and pre['code']==REV and pre['solver_faults']==0
    out={key:info[key] for key in ('age','parent','code','log','first','initial','pilot','lr',
                                    'training','entropy_on','entropy_off','changes')}
    out.update(dataset=m,copies=DENSE,sha=info['model']['sha'],receipt=digest(HERE/'reachgrowplain84.json'),
               release=digest(path.parent/'record.json'))
    assert digest(path)==out['sha']
    return str(path),out


def source(root,label):
    k,m,a=parse(label)
    cmd=[sys.executable,str(Path(__file__).resolve()),'read',str(root),label]
    name,out=json.loads(subprocess.check_output(cmd))
    path=Path(name)
    assert path.name==f'model_{a}000.pt' and digest(path)==out['sha']
    assert out['age']==a*1000 and out['receipt']==digest(HERE/f'reachgrowplain{k}.json')
    return path,out


def job(root,host,label,seed):
    from five_banks import BANKS
    assert host=='original' and seed in BANKS and parse(label)[1] in SEALS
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
