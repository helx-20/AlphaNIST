"""Transfer a milestone together with its immutable log prefix and smoke-test evidence."""
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import torch

from span_state import trace,spec,cut,verified,confirm_model,AGES,TRAIN
from span_restore import PARENT,stem
from pool_publish import files
from state_risk import digest


def members(age):
    return (*files(age),'pilot.json','record.json')


def inspect(folder,age):
    assert age in AGES
    tag,n=spec(age)
    log,model,*params=files(age)
    pilot=folder/'pilot.json'
    r=trace((folder/log).read_bytes(),age)
    pr=json.loads(pilot.read_bytes())
    assert r['stem']==tag and pr['stem']==stem(36) and pr['code']==TRAIN and pr['parent']==PARENT
    assert pr['entropy_on']==24 and pr['entropy_off']==12 and pr['solver_faults']==0
    path=folder/model
    info=confirm_model(path,age,r['lr'])
    r.update(model=info,pilot=digest(pilot),config={k:digest(folder/k) for k in params})
    return r


def collect(folder,age):
    tag,n=spec(age)
    log=Path(tag+'.log')
    raw=cut(log.read_bytes(),age)
    src=verified(log,age)
    assert src==Path(raw.splitlines()[-1].split()[1].decode())
    a,b=[Path(x.split()[1]) for x in raw.decode().splitlines() if x.startswith('CONTINUE ')]
    assert a==b and digest(a)==PARENT
    pilot=Path(stem(36)+'.json')
    evidence=json.loads(pilot.read_bytes())
    assert evidence['log']==digest(pilot.with_suffix('.log'))
    assert evidence['checkpoints'][-1]==dict(age=59036,**confirm_model(verified(pilot.with_suffix('.log'),59036),59036,evidence['lr']))
    for k in members(age)[:-1]:
        dest=folder/k
        dest.parent.mkdir(parents=True,exist_ok=True)
        source=pilot if k=='pilot.json' else (src.parent/k)
        dest.write_bytes(raw if k=='prefix.log' else source.read_bytes())
    report=inspect(folder,age)
    assert report['model']['sha']==digest(src)
    (folder/'record.json').write_text(json.dumps(report,sort_keys=True,allow_nan=False))
    return report


def pack(target,age):
    with TemporaryDirectory(dir=target.parent) as dest:
        tmp=Path(dest)
        report=collect(tmp,age)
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


def location(root,age):
    assert age in AGES
    spec(age)
    return root/'transport50'/'review'/'span69'/str(age)/'adaptiveLong_five_4096_0'


def lookup(root,age):
    folder=location(root,age)
    report=json.loads((folder/'record.json').read_bytes())
    assert inspect(folder,age)==report
    return folder/f'model_{age}.pt',report


def unpack(root,archive,expected,age):
    assert digest(archive)==expected
    dest=location(root,age)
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
        assert report==inspect(stage,age)
        if dest.exists():
            assert all(digest(stage/k)==digest(dest/k) for k in members(age))
        else:
            stage.rename(dest)
    return lookup(root,age)[1]


if __name__=='__main__':
    torch.set_num_threads(2)
    os.umask(0o077)
    action,value,*args=sys.argv[1:]
    age=int(value)
    spec(age)
    if action=='pack':
        target,=args
        r=pack(Path(target),age)
    elif action=='install':
        root,archive,sha=args
        r=unpack(Path(root),Path(archive),sha,age)
    else:
        assert action=='check' and not args
        with TemporaryDirectory() as tmp:
            r=collect(Path(tmp),age)
    print('adaptive',age,r['log'],r['model']['sha'],r['pilot'],r['verified_at'],r['lr'])
