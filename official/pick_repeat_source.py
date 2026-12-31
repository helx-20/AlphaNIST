"""Bind second-seed replication models and their exact audit trail."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ARMS=('wpick','mixed')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def key(k,m,a):
    assert type(k) is int and k==84 and m in ARMS and type(a) is int and a in (k+1,k+2)
    return f'p{k+2}{m}{a}'


def parse(label):
    match=re.fullmatch(r'p(86)(wpick|mixed)(85|86)',label)
    assert match
    k,m,a=int(match[1])-2,match[2],int(match[3])
    assert key(k,m,a)==label
    return k,m,a


def device(label,bank):
    from five_banks import BANKS
    parse(label)
    return (0,0,1,0,1)[list(BANKS).index(bank)]


def resolve(k,m):
    from pick_repeat_build import build
    from importlib import import_module
    assert k==84 and m in ARMS
    name='pick86'+m+('v1' if m=='wpick' else 'v2')
    pin=Path(name).resolve()
    q=Path('audit'+name+'r1').resolve()
    rev=pin.with_suffix('.commit').read_text().strip()
    assert re.fullmatch('d131126[0-9a-f]{33}',rev)
    assert build(m,'84',rev,'check')==json.loads(pin.with_suffix('.json').read_bytes())
    subprocess.run(['sha256sum','--quiet','-c',str(pin.with_suffix('.sha'))],check=True)
    sys.path[:0]=list(map(str,[q,pin,Path('auditreachgrowplain84v1r1').resolve()]))
    mod='wpick' if m=='wpick' else 'packet'
    transfer=import_module(mod+'_transfer')
    state=import_module(mod+'_state')
    import more_plan as plan,search_trial,light_report
    assert all(Path(z.__file__).resolve().parent==pin for z in (plan,search_trial,light_report))
    assert all(Path(z.__file__).resolve().parent==q for z in (transfer,state))
    assert state.TRAIN==rev and state.AGES==((k+1)*1000,(k+2)*1000)
    assert plan.NAME=='growplain' and plan.RECEIPT==json.loads((pin/"reach.json").read_bytes())
    assert plan.RECEIPT['age']==1000*k and plan.RECEIPT['job']=='SearchGrowplainS78U4000'
    assert state.SEEDS==plan.SEEDS==(90,91)
    # The builder imported the 82/84 reference into sys.modules. Load this audit's 90 version by path.
    from importlib.util import spec_from_file_location,module_from_spec
    spec=spec_from_file_location('repeat_rng',(q/'pick_bracket.py'))
    br=module_from_spec(spec)
    spec.loader.exec_module(br)
    br.ordinary(HERE,90)
    return transfer,plan.RECEIPT,rev,br


def read(root,label,probe=False):
    k,m,a=parse(label)
    transfer,parent,REV,br=resolve(k,m)
    if probe:
        return m,transfer.AGES,REV
    path,info=transfer.lookup(root,m,a*1000)
    assert path.parents[2].name==f'pick{k+2}' and path.parent.name==m+'_five_4096_0'
    assert info['stem']==m.capitalize()+'GrowplainS90U2000'
    assert info['method']==m and info['code']==REV and info['arm']=='control'
    assert info['parent']==parent['actor'] and info['entropy_on']==(a-k)*1000 and info['entropy_off']==0
    assert info['age']==a*1000 and info['ticks']==128*(a-k)*1000 and info['solver_faults']==0
    assert [x['at'] for x in info['changes']]==([256000] if a==k+2 else [])
    pilot=HERE/(info['stem'][:-4]+'36.json')
    pre=json.loads(pilot.read_bytes())
    assert info['pilot']==digest(pilot) and pre['total']['steps']==4*36*262144
    assert pre['method']==m and pre['total']['selected']==36*262144 and pre['updates']==36
    assert pre['rng_base']==br.evidence(pre,90,HERE)
    assert pre['parent']==parent['actor'] and pre['code']==REV and pre['solver_faults']==0
    out={key:info[key] for key in ('age','parent','code','log','first','initial','pilot','lr',
                                    'training','entropy_on','entropy_off','changes')}
    out.update(dataset=m,copies=None,sha=info['model']['sha'],receipt=digest(HERE/'SearchGrowplainS78U4000.json'),
               release=digest(path.parent/'record.json'))
    assert digest(path)==out['sha'] and out['receipt']==parent['audit']
    return str(path),out


def source(root,label):
    k,m,a=parse(label)
    cmd=[sys.executable,str(Path(__file__).resolve()),'read',str(root),label]
    name,out=json.loads(subprocess.check_output(cmd))
    path=Path(name)
    assert path.name==f'model_{a}000.pt' and digest(path)==out['sha']
    assert out['age']==a*1000 and out['receipt']==digest(HERE/'SearchGrowplainS78U4000.json')
    return path,out


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[1] in ('read','probe')
    print(json.dumps(read(Path(sys.argv[2]),sys.argv[3],sys.argv[1]=='probe'),allow_nan=False))
