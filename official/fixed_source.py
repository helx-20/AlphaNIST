"""Resolve each evaluation through its pinned training and replay directories."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

from reach_parent import BANK
from fixed_build import revision,REPO,GATE,pair_code,receipt
from fixed_draw import TAGS,admitted

HERE=REPO/'official'



def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def key(k,m,a):
    assert type(k) is int and k in (72,76) and m in TAGS
    assert type(a) is int and k<a<=k+4
    return f'n{k+4}{m}{a}'


def parse(label):
    hit=re.fullmatch(r'n(76|80)(fixedplain|fixedfork)(7[3-9]|80)',label)
    assert hit
    s,m,t=hit.groups()
    k,a=int(s)-4,int(t)
    assert key(k,m,a)==label
    return k,m,a


def device(label,bank):
    from five_banks import BANKS
    parse(label)
    return [0,0,1,0,1][list(BANKS).index(bank)]


def parent(k,m):
    assert k in (72,76) and m in TAGS
    return HERE/('reachgrowplain72.json' if k==72 else receipt(m))


def resolve(k,m):
    from sprint_review import overlay,base
    from sprint_gate import decision
    from fixed_review import review
    assert k in (72,76) and m in TAGS
    pin=Path(f'renew{k+4}{m}v1').resolve()
    folder=Path('audit'+pin.name+'r1').resolve()
    record=json.loads(parent(k,m).read_bytes())
    gate=json.loads((HERE/GATE).read_bytes())
    code=revision(REPO,GATE)
    if k==72:
        from reach_parent import validate
        validate(record)
        assert record['source']=='growplain'
        rev=code
        extra=()
    else:
        rev=revision(REPO,receipt(m))
        assert record['source']=='growtree' and record['job']==f'Renew{m.capitalize()}S74U4000'
        assert record['code']==code and code!=rev
        extra=(parent(k,m).read_bytes(),code)
    assert pin.with_suffix('.commit').read_text().strip()==rev
    assert record['age']==k*1000 and (pin/'reach.json').read_bytes()==parent(k,m).read_bytes()
    sel=decision(HERE)
    data,proof=pair_code(REPO,m,sel,gate,*extra)
    assert data['fixed.json']==(HERE/GATE).read_bytes()
    assert proof==json.loads(pin.with_suffix('.json').read_bytes())
    auditor=review(REPO,overlay(base(REPO),sel,code),proof,rev,data)
    assert {s:sha256(v).hexdigest() for s,v in auditor.items()}==json.loads(folder.with_suffix('.json').read_bytes())
    for directory,files in ((pin,data),(folder,auditor)):
        stored={p.relative_to(directory).as_posix():p.read_bytes() for p in directory.rglob('*')
                if p.is_file() and '__pycache__' not in p.parts}
        assert stored==files
    return folder,pin,record,rev


def release(k,m,a,record,rev,info,cfg):
    key(k,m,a)
    age=a*1000
    assert info['stem']==f"Renew{m.capitalize()}S{74 if k==72 else 76}U4000" and info['rule']=='price'
    pins=admitted(cfg)
    assert info['limit']==cfg['split_limit'] and info['fit']==cfg['fit']
    assert info['fixed_law']==pins['law'] and info['fixed_tag']==m
    assert info['fixed_gate']==digest(HERE/GATE)
    assert len(info['buffers'])==2*len(info['changes']) and all(v['tv']==0. for v in info['changes'])
    assert info['bank']==BANK and info['code']==rev and info['arm']=='tree'
    assert info['method']=='growtree' and info['parent']==record['actor'] and info['age']==age
    assert info['ticks']==(age-k*1000)*32 and not info['solver_faults']
    assert info['entropy_on']==(age-k*1000) and info['entropy_off']==0
    assert [x['at'] for x in info['changes']]==[t for t in (64000,128000) if t<=info['ticks']]
    return dict(sha=info['model']['sha'],**{h:info[h] for h in (
        'age','parent','log','first','initial','pilot','lr','training','entropy_on','entropy_off',
        'changes','rule','fit','center','limit','actions','fixed_tag','fixed_law','buffers')})


def milestone(root,folder,pin,age,probe):
    """The build verifier itself imports the working tree's more_plan.
    Launch replay only after verification, without inheriting any of those modules.
    """
    code="""import sys,json
from pathlib import Path
folder,pin,root,age,probe=sys.argv[1:]
sys.path[:0]=[folder,pin]
import more_transfer as transfer,more_plan as plan,more_state
assert Path(transfer.__file__).resolve().parent==Path(folder)
assert Path(more_state.__file__).resolve().parent==Path(folder)
assert Path(plan.__file__).resolve().parent==Path(pin)
assert tuple(more_state.AGES)==tuple(plan.AGES)
assert int(age) in plan.AGES and probe in ('0','1')
result=[] if probe=='1' else list(transfer.lookup(Path(root),'growtree',int(age)))
if result:
    result[0]=str(result[0])
print(json.dumps([plan.RECEIPT,plan.NAME,plan.AGES,result],allow_nan=False))"""
    cmd=[sys.executable,'-I','-c',code,str(folder),str(pin),str(root),str(age),str(int(probe))]
    return json.loads(subprocess.check_output(cmd))


def read(root,label,probe=False):
    k,m,a=parse(label)
    folder,pin,record,rev=resolve(k,m)
    receipt,name,ages,result=milestone(root,folder,pin,a*1000,probe)
    assert receipt==record and a*1000 in ages
    cfg=json.loads((HERE/GATE).read_bytes())
    h=digest(parent(k,m))
    if probe:
        assert not result
        return name,tuple(ages),h
    path,info=result
    path=Path(path)
    assert path.name==f'model_{a}000.pt' and path.parents[2].name==f'renew{k+4}{m}'
    item=release(k,m,a,record,rev,info,cfg)
    assert digest(path)==item['sha']
    return str(path),dict(**item,receipt=h,release=digest(path.parent/'record.json'),gate=digest(HERE/GATE))


def source(root,label):
    k,m,a=parse(label)
    cmd=[sys.executable,str(Path(__file__).resolve()),'read',str(root),label]
    name,out=json.loads(subprocess.check_output(cmd))
    path=Path(name)
    assert path.name==f'model_{a}000.pt' and digest(path)==out['sha']
    assert out['age']==a*1000 and out['receipt']==digest(parent(k,m)) and out['gate']==digest(HERE/GATE)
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
