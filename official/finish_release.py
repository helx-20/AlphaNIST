"""Transfer a completed 64k restart only with its pilot and audited training record."""
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import torch
from finish_lock import TRIALS,spec
from finish_state import trace,cut,agree,doc
from light_report import checkpoint
from pool_publish import files
from state_risk import digest,load


def members(kind):
    assert kind in TRIALS
    return (*files(65000),'pilot.json','training.json')


def location(root,kind):
    assert kind in TRIALS
    study='finish65'
    return root/'transport50'/'review'/study/(kind+'_five_4096_0')


def inspect(folder,kind):
    log,model,agent,env,pilot,training=members(kind)
    proof=json.loads((folder/training).read_bytes())
    smoke=json.loads((folder/pilot).read_bytes())
    assert proof['pilot']==digest(folder/pilot) and smoke['stem']==spec(kind,40)[0]
    assert smoke['updates']==40 and smoke['solver_faults']==0
    anchors,stamp=doc()
    assert smoke['anchors']==proof['anchors']==stamp
    agree(smoke,proof)
    actual=trace((folder/log).read_bytes(),kind,1000,anchors)
    assert all(proof[k]==v for k,v in actual.items())
    p=folder/model
    assert checkpoint(p,proof['age']-53000,proof['entropy'])==proof['model']
    state=load(p)['optimizer_state_dict']
    assert [g['lr'] for g in state['param_groups']]==[proof['lr']]
    assert all(torch.isfinite(t).all() for v in state['state'].values() for t in v.values() if torch.is_tensor(t))
    return p,dict(sha=proof['model']['sha'],log=proof['prefix'],audit=digest(folder/training),
                  config=[digest(folder/agent),digest(folder/env)],
                  **{k:proof[k] for k in ('code','age','method','stem','start','lr','pilot','initial','first',
                                            'table','ratio','classifier','risk','anchors','arm','source')})


def pack(output,kind):
    tag=spec(kind,1000)[0]
    test=spec(kind,40)[0]
    for stem in (tag,test):
        record=json.loads(Path(stem+'.json').read_bytes())
        assert record['log']==digest(Path(stem+'.log'))
        assert Path(stem+'.out').read_text().endswith('DONE\n')
    raw=cut(Path(tag+'.log').read_bytes(),1000)
    src=Path(raw.splitlines()[-1].split()[1].decode())
    with TemporaryDirectory(dir=output.parent) as tmp:
        root=Path(tmp)
        log,model,agent,env,pilot,training=members(kind)
        (root/log).write_bytes(raw)
        (root/'params').mkdir()
        for k,path in [(model,src),(agent,src.parent/agent),(env,src.parent/env),
                       (training,Path(tag+'.json')),(pilot,Path(test+'.json'))]:
            (root/k).write_bytes(path.read_bytes())
        _,report=inspect(root,kind)
        with tarfile.open(root/'model.tar','w',format=tarfile.USTAR_FORMAT) as tar:
            for k in members(kind):
                data=(root/k).read_bytes()
                v=tarfile.TarInfo(k)
                v.mode=0o600
                v.size=len(data)
                tar.addfile(v,BytesIO(data))
        compressed=root/'model.zst'
        subprocess.run(['zstd','-q','-1',str(root/'model.tar'),'-o',str(compressed)],check=True)
        if output.exists():
            assert digest(output)==digest(compressed)
        else:
            os.link(compressed,output)
        return report


def install(root,kind,archive,sha):
    assert digest(archive)==sha
    dest=location(root,kind)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root=Path(tmp)
        stage=root/'checked'
        stage.mkdir()
        subprocess.run(['zstd','-q','-d',str(archive),'-o',str(root/'model.tar')],check=True)
        with tarfile.open(root/'model.tar','r:') as tar:
            assert tar.getnames()==list(members(kind))
            for entry in tar:
                assert entry.isfile() and 0<entry.size<128*1024**2
                path=stage/entry.name
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as out:
                    out.write(tar.extractfile(entry).read())
        report=inspect(stage,kind)[1]
        if dest.exists():
            assert all(digest(stage/k)==digest(dest/k) for k in members(kind))
        else:
            stage.rename(dest)
    assert report==inspect(dest,kind)[1]
    return report


if __name__=='__main__':
    torch.set_num_threads(2)
    os.umask(0o077)
    command,kind,*args=sys.argv[1:]
    assert kind in TRIALS
    if command=='pack':
        target,=args
        result=pack(Path(target),kind)
    else:
        assert command=='install'
        folder,source,want=args
        result=install(Path(folder),kind,Path(source),want)
    print(kind,result['sha'],result['audit'],result['lr'])
