"""Move policy checkpoints privately with the locked method, seed, prefix and smoke-test report."""
from ast import literal_eval
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import torch

from five_banks import OFFICIAL
from joint_compare import verified
from light_report import checkpoint,progress
from pool_publish import cut,files,BANK,MATERIAL,REFERENCE,TABLE,LR,CLASSIFIER
from replica_build import SMOKE,SEED_PAIRS
from replica_choice import check,CONTROL,family
from state_risk import digest,load

TRAIN='739317668464cae7fa2db9bb147865c67b31d345'
SIM='2b21af59b17d7dd645db68b61eb457d396cfbf9f'
FLAT='1ccc484f4963d579cd253277fb77e59354d5b358b825fa86f93a28f82120624e'
AGES=(57000,58000,59000)
FORKS={'histtree':50,'histlight':200,'histplain':0,CONTROL:0}


def identify(method,seed,age):
    kind=family(method)
    if age==54036:
        assert seed==SMOKE
    else:
        assert age in AGES and seed in sum(SEED_PAIRS,())
    stem=f'Search{method.capitalize()}S{seed}U{36 if age==54036 else 5000}'
    return stem,kind,'tree' if method.endswith(('tree','light')) else 'control'


def updates(lines,kind,method,seed,n,seen):
    """Check classifier or history events through the last completed update in the sealed log."""
    ready=[]
    times=[]
    def entries(tag):
        return [s.split() for s in lines if s.startswith(tag+' ')]
    if kind=='refresh':
        times=[512,1024] if n==36 else [64000,128000]
        assert sorted(entries('FLOW_START'))==[
            ['FLOW_START',str(i),CLASSIFIER,*map(str,times)] for i in range(2)]
    else:
        assert not entries('FLOW_START') and not entries('FLOW_READY')
    if kind=='history':
        if method!=CONTROL:
            times=[512,1024] if n==36 else [3200*j for j in range(1,11)]+[16000*j for j in range(3,10)]
        assert sorted(entries('HISTORY_START'))==[
            ['HISTORY_START',str(s),method,'28800',str(FORKS[method]),*map(str,times)] for s in (seed,seed+1)]
    else:
        assert not entries('HISTORY_START') and not entries('HISTORY_READY')
    if kind=='fixed':
        return ready
    tag='FLOW_READY' if kind=='refresh' else 'HISTORY_READY'
    events=entries(tag)
    due=[t for t in times if t<=seen*32]
    assert len(events)==2*len(due)
    previous=[4096,4096]
    for t in due:
        a,b=sorted(r for r in events if int(r[2])==t)
        if kind=='refresh':
            assert [a[1],b[1]]==['0','1'] and a[3:5]==b[3:5] and a[6:]==b[6:] and len(a)==len(b)==7
            keys=a[3:5]
            offsets=[int(a[5]),int(b[5])]
        else:
            assert [int(a[1]),int(b[1])]==[seed,seed+1] and a[4:]==b[4:] and len(a)==len(b)==6
            keys=a[4:5]
            offsets=[int(a[3]),int(b[3])]
        assert all(re.fullmatch('[a-f0-9]{64}',s) for s in keys)
        assert all(cur>old for cur,old in zip(offsets,previous,strict=True))
        assert 0<=float(a[-1])<=1
        ready.append(dict(at=t,keys=keys,offsets=offsets,tv=float(a[-1])))
        previous=offsets
    return ready


def trace(raw,method,seed,age,pilot,choice):
    winner=check(choice)
    assert method in (winner,CONTROL)
    stem,kind,arm=identify(method,seed,age)
    table=FLAT if method==CONTROL else TABLE
    assert pilot['stem']==identify(method,SMOKE,54036)[0] and pilot['updates']==36
    assert pilot['solver_faults']==0 and pilot['arm']==arm and pilot['start']==OFFICIAL
    assert pilot['reference']['table']==table and pilot['reference']['sha']==REFERENCE
    assert [a['seed'] for a in pilot['ranks']]==[SMOKE,SMOKE+1]
    assert all(r['material']==MATERIAL and 0<=r['error']<=1.e-4 for r in pilot['ranks'])
    assert raw==cut(raw,age)
    lines=raw.decode().splitlines()
    assert not any('SOLVER_FAULT' in s or s.startswith(('Traceback','RuntimeError','FIVE_FAILURE ')) for s in lines)
    def rows(k):
        return [s for s in lines if s.startswith(k+' ')]
    header,=rows('HOST_RUN')
    _,tag,g,h,sim,code=header.split()
    assert tag==stem and (sim,code)==(SIM,TRAIN) and int(g) in (0,2,4,6) and int(h)==int(g)+1
    assert rows('CAP')==['CAP 0.0']*2 and len(rows('FIVE_OFFICIAL'))==2
    assert all('success_reward' in s and 'weight=25.0' in s for s in rows('FIVE_OFFICIAL'))
    a,b=rows('CONTINUE')
    assert a==b and a.split()[2:6]==['next','54001','lr',str(LR)] and a.split()[1].endswith('/model_54000.pt')
    n=36 if age==54036 else 5000
    cutover=24 if n==36 else 4000
    step=age-54000
    ticks=step*32
    verdict,path,limit,sealed=lines[-1].split()
    p=Path(path)
    assert verdict=='VERIFIED' and int(limit)==ticks and p.name==f'model_{age}.pt'
    assert p.parent.name.endswith('_five_4096_0') and p.parent.parents[3].name==stem
    assert p.parent.parts[-4:-1]==('logs','rsl_rl','nist')
    assert lines.count(f'STAGED {path} {ticks}')==1
    sealed=int(sealed)
    assert ticks<=sealed<=ticks+352
    seen=sealed//32-1 if step<n else n
    if step<n:
        assert step<=seen<n and sealed%32==0 and not rows('TRAIN_END')
    audits=[x.split(' lr ') for x in rows('AUDIT')]
    assert [int(x.split()[1]) for x,_ in audits]==list(range(32,seen*32+1,32))
    count=np.asarray([literal_eval(x.split(' ',2)[2]) for x,_ in audits])
    assert count.shape==(seen,5) and count.dtype.kind in 'iu' and count.min()>=0
    assert not count[:,[0,4]].any() and (np.diff(count,axis=0)>=0).all()
    if step==n:
        assert rows('TRAIN_END')==[f'TRAIN_END {ticks} {count[-1].tolist()}']
    assert len(rows('POOL_UPDATE'))==2*seen
    start=[]
    rates=[]
    for i,s in enumerate((seed,seed+1)):
        for key in (f'POOL_START {s} {REFERENCE} {MATERIAL} {table}',
                    f'POOL_PARENT {s} {OFFICIAL} 54000 1080020 8650883072 {LR}',
                    f'POOL_TABLE {s} {BANK} 262144',f'PPO_REDUCTION {s} loss rollout',
                    f'LIGHT_START {arm} {s} 54001 0.995 0.9 0.006 0.01',f'SEARCH_START {stem} {s} 0.006 {n}'):
            assert lines.count(key)==1,key
        one,=[r.split() for r in rows('TARGET_START') if r.startswith(f'TARGET_START {arm} {s} ')]
        assert one[3]==BANK and re.fullmatch('[a-f0-9]{64}',one[4])
        assert 0<=float(one[5])<=1.e-4 and one[6:]==['0','age_zero']
        start.append(one[4])
        assert (one[4]==pilot['ranks'][i]['initial'])==(seed==SMOKE)
        vals=[r.split() for r in rows('POOL_UPDATE') if r.startswith(f'POOL_UPDATE {s} ')]
        assert [int(r[2]) for r in vals]==list(range(1,seen+1))
        assert [float(r[3]) for r in vals]==[.006]*min(seen,cutover)+[0.]*max(0,seen-cutover)
        rates.append([float(r[4]) for r in vals])
    assert rates[0]==rates[1] and [float(v) for _,v in audits]==[LR]+rates[0][:-1]
    assert min(rates[0])>=9.9999997e-6 and max(rates[0])<=.010001
    changes=updates(lines,kind,method,seed,n,seen)
    summary=None
    if step>=100:
        total=np.sum(progress(lines,'control',seen)['FIVE_WINDOW'][:step//100],axis=0)
        assert total[:,1].sum()==count[step-1,1] and total[:,0].sum()==ticks*8192
        summary=total.tolist()
    return dict(stem=stem,age=age,method=method,seed=seed,arm=arm,parent=OFFICIAL,bank=BANK,code=TRAIN,
                sim=SIM,initial=start,changes=changes,entropy_on=min(step,cutover),entropy_off=max(0,step-cutover),
                ticks=ticks,verified_at=sealed,lr=rates[0][step-1],training=summary,
                solver_faults=0,log=sha256(raw).hexdigest())


def members(age):
    return (*files(age),'pilot.json','record.json')


def inspect(folder,name,seed,age):
    stem,_,_=identify(name,seed,age)
    log,model,*params=files(age)
    pilot=folder/'pilot.json'
    choice=Path('replicaChoice63.json')
    r=trace((folder/log).read_bytes(),name,seed,age,json.loads(pilot.read_bytes()),json.loads(choice.read_bytes()))
    r['choice']=digest(choice)
    assert r['stem']==stem
    path=folder/model
    info=checkpoint(path,age-53000,.006)
    opt=load(path)['optimizer_state_dict']
    assert [g['lr'] for g in opt['param_groups']]==[r['lr']]
    assert all(torch.isfinite(x).all() for item in opt['state'].values() for x in item.values() if torch.is_tensor(x))
    r.update(model=info,pilot=digest(pilot),config={k:digest(folder/k) for k in params})
    return r


def collect(folder,name,seed,age):
    tag,_,_=identify(name,seed,age)
    log=Path(tag+'.log')
    raw=cut(log.read_bytes(),age)
    src=verified(log,age,offset=1000)
    assert src==Path(raw.splitlines()[-1].split()[1].decode())
    assert digest(Path(Path('base63.path').read_text().strip()))==OFFICIAL
    pilot=Path(identify(name,SMOKE,54036)[0]+'.json')
    evidence=json.loads(pilot.read_bytes())
    assert evidence['log']==digest(pilot.with_suffix('.log'))
    assert evidence['model']==checkpoint(verified(pilot.with_suffix('.log'),54036,offset=1000),1036,.006)
    for k in members(age)[:-1]:
        dest=folder/k
        dest.parent.mkdir(parents=True,exist_ok=True)
        source=pilot if k=='pilot.json' else (src.parent/k)
        dest.write_bytes(raw if k=='prefix.log' else source.read_bytes())
    report=inspect(folder,name,seed,age)
    assert report['model']['sha']==digest(src)
    (folder/'record.json').write_text(json.dumps(report,sort_keys=True,allow_nan=False))
    return report


def pack(target,name,seed,age):
    with TemporaryDirectory(dir=target.parent) as dest:
        tmp=Path(dest)
        report=collect(tmp,name,seed,age)
        with tarfile.open(tmp/'private.tar','w',format=tarfile.USTAR_FORMAT) as out:
            for k in members(age):
                data=(tmp/k).read_bytes()
                entry=tarfile.TarInfo(k)
                entry.mode=0o600
                entry.size=len(data)
                out.addfile(entry,BytesIO(data))
        stage=tmp/'private.zst'
        subprocess.run(['zstd','-q','-1',str(tmp/'private.tar'),'-o',str(stage)],check=True)
        if target.exists():
            assert digest(target)==digest(stage)
        else:
            os.link(stage,target)
    return report


def location(root,name,seed,age):
    identify(name,seed,age)
    return root/'transport50'/'review'/'replicas63'/str(seed)/str(age)/(name+'_five_4096_0')


def lookup(root,name,seed,age):
    folder=location(root,name,seed,age)
    report=json.loads((folder/'record.json').read_bytes())
    assert inspect(folder,name,seed,age)==report
    return folder/f'model_{age}.pt',report


def unpack(root,archive,expected,name,seed,age):
    assert digest(archive)==expected
    dest=location(root,name,seed,age)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as work:
        tmp=Path(work)
        subprocess.run(['zstd','-q','-d',str(archive),'-o',str(tmp/'private.tar')],check=True)
        stage=tmp/'ready'
        stage.mkdir()
        with tarfile.open(tmp/'private.tar','r:') as stream:
            assert stream.getnames()==list(members(age))
            for entry in stream:
                assert entry.isfile() and 0<entry.size<128*1024**2
                p=stage/entry.name
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as f:
                    f.write(stream.extractfile(entry).read())
        report=json.loads((stage/'record.json').read_bytes())
        assert report==inspect(stage,name,seed,age)
        if dest.exists():
            assert all(digest(stage/k)==digest(dest/k) for k in members(age))
        else:
            stage.rename(dest)
    return lookup(root,name,seed,age)[1]


if __name__=='__main__':
    torch.set_num_threads(2)
    os.umask(0o077)
    action,name,key,value,*args=sys.argv[1:]
    seed=int(key)
    age=int(value)
    identify(name,seed,age)
    if action=='pack':
        target,=args
        r=pack(Path(target),name,seed,age)
    elif action=='install':
        root,archive,sha=args
        r=unpack(Path(root),Path(archive),sha,name,seed,age)
    else:
        assert action=='check' and not args
        with TemporaryDirectory() as tmp:
            r=collect(Path(tmp),name,seed,age)
    print(name,seed,age,r['log'],r['model']['sha'],r['pilot'],r['verified_at'],r['lr'])
