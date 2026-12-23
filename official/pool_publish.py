"""Release only verified milestones for evaluation while the same job keeps training.

Everything inside the archive (including the log prefix) remains private to the two hosts.
The final training audit checks that the prefix was left unchanged.
"""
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
from state_risk import digest,load

ARMS=('poolplain','pooltree','flowplain','flowtree')
BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
REFERENCE='242054cd0010fae58c48d80e89ff604fa877b1950a543c9a50cad11d20882d1a'
MATERIAL='aa8548a75551c1f07271e92321e2cb23d7df32fbbff0955ee920ea97cc5ef679'
TABLE='93ce584f7d152845e0eb374610c93a145f9cc8117eeec7f4b8b9916f343f4e55'
CLASSIFIER='16be69ce759c105ba87aa40eccfe4216f6055f5b00eb3b724a393230d132a2e1'
INITIAL=('9290243c729abe9e88a6b4c499a83b82ea7f4ff42a75a8a714927e51581903ee',
         '56278514fff78eca6e030ac0587221841f6912c5fe39a0ce009bdd951c16548d')
LR=5.0625003495952114e-05
MILESTONES=tuple(range(55000,59001,1000))


def identity(name,age):
    assert name in ARMS
    assert age==54036 or age in range(54200,59001,200)
    budget=36 if age==54036 else 5000
    tag=f'Search{name.capitalize()}S66U{budget}'
    return tag,budget,('tree' if name.endswith('tree') else 'control')


def cut(raw,age):
    ticks=(age-54000)*32
    matches=list(re.finditer(rb'(?m)^VERIFIED [^ \r\n]+ '+str(ticks).encode()+rb' [0-9]+\n',raw))
    only,=matches
    return raw[:only.end()]


def trace(raw,name,age):
    tag,budget,arm=identity(name,age)
    updates=age-54000
    ticks=updates*32
    assert raw==cut(raw,age)
    lines=raw.decode('utf-8').splitlines()
    assert not any('SOLVER_FAULT' in x or x.startswith(('Traceback','RuntimeError','FIVE_FAILURE ')) for x in lines)
    def rows(k):
        return [x for x in lines if x.startswith(k+' ')]
    def parts(k):
        return [x.split() for x in rows(k)]
    assert rows('CAP')==['CAP 0.0']*2 and len(rows('FIVE_OFFICIAL'))==2
    assert len(rows('CONTINUE'))==2 and len(set(rows('CONTINUE')))==1
    assert parts('CONTINUE')[0][2:6]==['next','54001','lr',str(LR)]
    _,path,limit,sealed=lines[-1].split()
    p=Path(path)
    assert lines[-1].startswith('VERIFIED ') and int(limit)==ticks
    assert p.name==f'model_{age}.pt' and p.parent.name.endswith('_five_4096_0')
    assert p.parent.parents[3].name==tag and p.parent.parts[-4:-1]==('logs','rsl_rl','nist')
    assert rows('STAGED').count(f'STAGED {p} {ticks}')==1
    # The guard releases on the first complete batch after the last live path
    # spanning the cutoff ends, or step by step during the terminal flush.
    sealed=int(sealed)
    assert ticks<=sealed<=ticks+352
    n=(sealed//32-1 if updates<budget else updates)
    if updates<budget:
        assert sealed%32==0 and updates<=n<budget and not rows('TRAIN_END')
    else:
        assert len(rows('TRAIN_END'))==1
    audited=[x.split(' lr ') for x in rows('AUDIT')]
    assert [int(x.split()[1]) for x,_ in audited]==list(range(32,32*n+1,32))
    counts=np.asarray([literal_eval(x.split(' ',2)[2]) for x,_ in audited])
    assert counts.shape==(n,5) and counts.dtype.kind in 'iu'
    assert (counts>=0).all() and not counts[:,[0,4]].any() and (np.diff(counts,axis=0)>=0).all()
    if updates==budget:
        assert rows('TRAIN_END')==[f'TRAIN_END {ticks} {counts[-1].tolist()}']
    switch=24 if budget==36 else 4000
    rates=[]
    for j,seed in enumerate((66,67)):
        for s in (f'POOL_PARENT {seed} {OFFICIAL} 54000 1080020 8650883072 {LR}',
                  f'POOL_TABLE {seed} {BANK} 262144',
                  f'PPO_REDUCTION {seed} loss rollout',
                  f'LIGHT_START {arm} {seed} 54001 0.995 0.9 0.006 0.01',
                  f'SEARCH_START {tag} {seed} 0.006 {budget}',
                  f'TARGET_START {arm} {seed} {BANK} {INITIAL[j]} 0.0 0 age_zero',
                  f'POOL_START {seed} {REFERENCE} {MATERIAL} {TABLE}'):
            assert lines.count(s)==1,s
        vals=[a for a in parts('POOL_UPDATE') if int(a[1])==seed]
        assert [int(x[2]) for x in vals]==list(range(1,n+1))
        assert [float(x[3]) for x in vals]==[.006 if i<=switch else 0. for i in range(1,n+1)]
        rates.append([float(x[4]) for x in vals])
    assert len(rows('POOL_UPDATE'))==2*n and rates[0]==rates[1]
    assert [float(v) for _,v in audited]==[LR]+rates[0][:-1]
    assert all(9.9999997e-6<=v<=.010001 for v in rates[0])
    refresh=[]
    if name.startswith('flow'):
        changes=(512,1024) if budget==36 else (64000,128000)
        assert sorted(rows('FLOW_START'))==[f'FLOW_START {j} {CLASSIFIER} {changes[0]} {changes[1]}' for j in range(2)]
        expected=[t for t in changes if t<=32*n]
        assert len(rows('FLOW_READY'))==2*len(expected)
        for t in expected:
            a,b=sorted(x for x in parts('FLOW_READY') if int(x[2])==t)
            assert a[1]=='0' and b[1]=='1' and a[3:5]==b[3:5] and a[6]==b[6]
            assert all(re.fullmatch('[0-9a-f]{64}',v) for v in a[3:5])
            assert min(int(a[5]),int(b[5]))>=4096 and 0<float(a[6])<=1
            if t<=ticks:
                refresh.append(dict(at=t,classifier=a[3],record=a[4],offsets=[int(a[5]),int(b[5])]))
    else:
        assert not rows('FLOW_START') and not rows('FLOW_READY')
    win=progress(lines,'control',n)['FIVE_WINDOW']
    totals=np.sum(win[:updates//100],axis=0) if updates>=100 else None
    if totals is not None:
        assert totals[:,1].sum()==counts[updates-1,1]
    return dict(stem=tag,arm=arm,age=age,parent=OFFICIAL,original_bank=BANK,initial=list(INITIAL),
                ticks=ticks,verified_at=sealed,solver_faults=0,log=sha256(raw).hexdigest(),
                entropy_on=min(updates,switch),entropy_off=max(0,updates-switch),
                lr=rates[0][updates-1],refresh=refresh,
                training=None if totals is None else totals.tolist())


def files(age):
    return ('prefix.log',f'model_{age}.pt','params/agent.yaml','params/env.yaml')


def inspect(folder,name,age):
    log,model,*params=files(age)
    record=trace((folder/log).read_bytes(),name,age)
    path=folder/model
    info=checkpoint(path,age-53000,.006)
    opt=load(path)['optimizer_state_dict']
    assert [g['lr'] for g in opt['param_groups']]==[record['lr']]
    assert all(torch.isfinite(t).all() for d in opt['state'].values() for t in d.values() if torch.is_tensor(t))
    record['model']=info
    record['config']={k:digest(folder/k) for k in params}
    return record


def source(name,age):
    tag,_,_=identity(name,age)
    log=Path(tag+'.log')
    raw=cut(log.read_bytes(),age)
    path=verified(log,age,offset=1000)
    assert path==Path(raw.splitlines()[-1].split()[1].decode())
    assert digest(Path(Path('base63.path').read_text().strip()))==OFFICIAL
    return raw,path


def pack(target,name,age):
    raw,path=source(name,age)
    with TemporaryDirectory(dir=target.parent) as temp:
        tmp=Path(temp)
        for k in files(age):
            dest=tmp/k
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(raw if k=='prefix.log' else (path.parent/k).read_bytes())
        report=inspect(tmp,name,age)
        assert report['model']['sha']==digest(path)
        (tmp/'record.json').write_text(json.dumps(report,sort_keys=True,allow_nan=False))
        with tarfile.open(tmp/'private.tar','w',format=tarfile.USTAR_FORMAT) as out:
            for k in (*files(age),'record.json'):
                b=(tmp/k).read_bytes()
                entry=tarfile.TarInfo(k)
                entry.mode=0o600
                entry.size=len(b)
                out.addfile(entry,BytesIO(b))
        stage=tmp/'private.zst'
        subprocess.run(['zstd','-q','-1',str(tmp/'private.tar'),'-o',str(stage)],check=True)
        if target.exists():
            assert digest(target)==digest(stage)
        else:
            os.link(stage,target)
    return report


def read(folder,name,age):
    assert folder.name==name+'_five_4096_0'
    report=json.loads((folder/'record.json').read_bytes())
    assert inspect(folder,name,age)==report
    return folder/f'model_{age}.pt',report


def unpack(directory,archive,expected,name,age):
    assert digest(archive)==expected
    folder=directory/(name+'_five_4096_0')
    if not folder.exists():
        directory.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=directory) as temp:
            tmp=Path(temp)
            subprocess.run(['zstd','-q','-d',str(archive),'-o',str(tmp/'private.tar')],check=True)
            stage=tmp/'ready'
            stage.mkdir()
            with tarfile.open(tmp/'private.tar','r:') as stream:
                assert stream.getnames()==[*files(age),'record.json']
                for entry in stream:
                    assert entry.isfile() and 0<entry.size<128*1024**2
                    dest=stage/entry.name
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    with dest.open('xb') as handle:
                        handle.write(stream.extractfile(entry).read())
            assert json.loads((stage/'record.json').read_bytes())==inspect(stage,name,age)
            stage.rename(folder)
    return read(folder,name,age)[1]


def lookup(root,name,age):
    identity(name,age)
    folder=root/'transport50'/'review'/'milestones63'/str(age)/(name+'_five_4096_0')
    return read(folder,name,age)


if __name__=='__main__':
    torch.set_num_threads(2)
    os.umask(0o077)
    action,name,value,*args=sys.argv[1:]
    age=int(value)
    identity(name,age)
    if action=='pack':
        dst,=args
        r=pack(Path(dst),name,age)
    elif action=='install':
        root,f,signature=args
        folder=Path(root)/'transport50'/'review'/'milestones63'/str(age)
        r=unpack(folder,Path(f),signature,name,age)
    else:
        assert action=='check' and not args
        raw,model=source(name,age)
        r=trace(raw,name,age)
        r['model']=checkpoint(model,age-53000,.006)
    print(name,age,r['log'],r['model']['sha'],r['verified_at'],r['lr'])
