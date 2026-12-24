"""Transfer a uniform checkpoint together with its immutable log prefix and smoke-test evidence."""
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import torch

from wider_state import cut,verified,AGES
from wider_plan import START,NAME
from wider_state import trace,ident as fixed
from light_report import checkpoint
from pool_publish import files
from state_risk import digest,load


def ident(name,age):
    assert name==NAME
    return (*fixed(age),'control')


def members(age):
    return (*files(age),'pilot.json','record.json')


def inspect(folder,name,age):
    assert age in AGES
    stem,_,_=ident(name,age)
    log,model,*params=files(age)
    pilot=folder/'pilot.json'
    r=trace((folder/log).read_bytes(),age,json.loads(pilot.read_bytes()))
    assert r['stem']==stem
    path=folder/model
    info=checkpoint(path,age-53000,.006)
    opt=load(path)['optimizer_state_dict']
    assert [g['lr'] for g in opt['param_groups']]==[r['lr']]
    assert all(torch.isfinite(x).all() for item in opt['state'].values() for x in item.values() if torch.is_tensor(x))
    r.update(log=r['prefix'],model=info,pilot=digest(pilot),config={k:digest(folder/k) for k in params})
    return r


def collect(folder,name,age):
    tag,_,_=ident(name,age)
    log=Path(tag+'.log')
    raw=cut(log.read_bytes(),age)
    src=verified(log,age)
    assert src==Path(raw.splitlines()[-1].split()[1].decode())
    a,b=[Path(x.split()[1]) for x in raw.decode().splitlines() if x.startswith('CONTINUE ')]
    assert a==b and digest(a)==START
    pilot=Path(ident(name,64036)[0]+'.json')
    evidence=json.loads(pilot.read_bytes())
    assert evidence['log']==digest(pilot.with_suffix('.log'))
    assert evidence['model']==checkpoint(verified(pilot.with_suffix('.log'),64036),11036,.006)
    for k in members(age)[:-1]:
        dest=folder/k
        dest.parent.mkdir(parents=True,exist_ok=True)
        source=pilot if k=='pilot.json' else (src.parent/k)
        dest.write_bytes(raw if k=='prefix.log' else source.read_bytes())
    report=inspect(folder,name,age)
    assert report['model']['sha']==digest(src)
    (folder/'record.json').write_text(json.dumps(report,sort_keys=True,allow_nan=False))
    return report


def pack(target,name,age):
    with TemporaryDirectory(dir=target.parent) as dest:
        tmp=Path(dest)
        report=collect(tmp,name,age)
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


def location(root,name,age):
    assert age in AGES
    ident(name,age)
    return root/'transport50'/'review'/'wider69'/str(age)/(name+'_five_4096_0')


def lookup(root,name,age):
    folder=location(root,name,age)
    report=json.loads((folder/'record.json').read_bytes())
    assert inspect(folder,name,age)==report
    return folder/f'model_{age}.pt',report


def unpack(root,archive,expected,name,age):
    assert digest(archive)==expected
    dest=location(root,name,age)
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
        assert report==inspect(stage,name,age)
        if dest.exists():
            assert all(digest(stage/k)==digest(dest/k) for k in members(age))
        else:
            stage.rename(dest)
    return lookup(root,name,age)[1]


if __name__=='__main__':
    torch.set_num_threads(2)
    os.umask(0o077)
    action,name,value,*args=sys.argv[1:]
    age=int(value)
    ident(name,age)
    if action=='pack':
        target,=args
        r=pack(Path(target),name,age)
    elif action=='install':
        root,archive,sha=args
        r=unpack(Path(root),Path(archive),sha,name,age)
    else:
        assert action=='check' and not args
        with TemporaryDirectory() as tmp:
            r=collect(Path(tmp),name,age)
    print(name,age,r['log'],r['model']['sha'],r['pilot'],r['verified_at'],r['lr'])
