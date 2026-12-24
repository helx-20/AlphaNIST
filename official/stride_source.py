"""Verify the independent prefix, actor and schedule for each official 4k extension."""
import json
from pathlib import Path
import re
import subprocess
import sys

from stride_parent import digest,phase,validate,SIM
from stride_review import TRAIN

HERE=Path(__file__).resolve().parent


def key(k,a):
    assert type(k) is type(a) is int and k<a<=k+4
    phase(k*1000)
    return f'a{k+4}ppo{a}'


def parse(name):
    match=re.fullmatch(r'a([0-9]+)ppo([0-9]+)',name)
    assert match
    end,a=map(int,match.groups())
    assert key(end-4,a)==name
    return end-4,a


def device(name,seed):
    from five_banks import BANKS
    parse(name)
    return list(BANKS).index(seed)%2


def resolve(k):
    from stride_build import build
    from stride_review import build as audit
    file=HERE/f'strideParent{k}.json'
    parent=json.loads(file.read_bytes())
    cfg=validate(parent)
    assert cfg['age']==k*1000
    pin=Path(f'stride{k+4}v1').resolve()
    folder=Path('audit'+pin.name+'r1').resolve()
    assert pin.with_suffix('.commit').read_text().strip()==TRAIN
    assert build(HERE.parent,pin,file.read_bytes(),False)==json.loads(pin.with_suffix('.json').read_bytes())
    assert audit(folder,pin,False)==json.loads(folder.with_suffix('.json').read_bytes())
    return folder,pin,parent,digest(file)


def release(k,a,parent,r):
    key(k,a)
    cfg=validate(parent)
    seed=cfg['first']
    assert cfg['age']==k*1000 and r['code']==TRAIN and r['sim']==SIM
    assert r['age']==a*1000 and r['stem']==f'AdaptiveLongS{seed}U4000'
    assert r['seeds']==[seed,seed+1] and not r['solver_faults']
    assert r['entropy_on']==(a-k)*1000 and r['entropy_off']==0
    assert r['parent']==parent['model']['sha'] and r['parent_report']==parent['report']
    assert r['total']['steps']==(a-k)*1000*262144
    windows=r['windows']
    assert [x['at'] for x in windows]==list(range(k*1000+100,a*1000+1,100))
    occ=r['occupancy']
    initial=[u+v for u,v in zip(*(x['first'] for x in r['first']),strict=True)]
    assert len(initial)==5 and sum(initial)==8192 and initial==occ['first']
    previous=initial
    resets=[0]*5
    for w in windows:
        live=w['active']
        assert len(live)==5 and sum(live)==8192 and min(live)>=0
        count=[v[1]+y-x for v,x,y in zip(w['by_task'],previous,live,strict=True)]
        assert min(count)>=0 and count==w['resets']
        resets=[u+v for u,v in zip(resets,count,strict=True)]
        previous=live
    assert previous==occ['last'] and resets==occ['resets']
    assert sum(resets)==r['total']['done']
    return dict(sha=r['model']['sha'],
                **{h:r[h] for h in ('age','parent','parent_report','log','pilot','lr','first',
                      'entropy_on','entropy_off','total','seeds','occupancy')})


def read(root,label,probe=False):
    """Each parent has an isolated runtime, including restoration and reset checks."""
    k,a=parse(label)
    folder,pin,parent,h=resolve(k)
    sys.path[:0]=[str(folder),str(pin)]
    import span_transfer as transfer
    import span_restore as restore
    assert Path(transfer.__file__).resolve().parent==folder
    assert Path(restore.__file__).resolve().parent==pin
    assert restore.RECEIPT==parent and restore.BASE==k*1000 and a*1000 in transfer.AGES
    if probe:
        return restore.stem(4000),transfer.AGES,h
    path,info=transfer.lookup(root,a*1000)
    assert path.name==f'model_{a}000.pt' and path.parents[2].name==f'stride{k+4}'
    item=release(k,a,parent,info)
    assert digest(path)==item['sha']
    return str(path),dict(**item,receipt=h,release=digest(path.parent/'record.json'))


def source(root,label):
    k,a=parse(label)
    cmd=[sys.executable,str(Path(__file__).resolve()),'read',str(root),label]
    name,out=json.loads(subprocess.check_output(cmd))
    path=Path(name)
    assert path.name==f'model_{a}000.pt' and digest(path)==out['sha']
    assert out['age']==a*1000 and out['receipt']==digest(HERE/f'strideParent{k}.json')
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
