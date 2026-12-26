"""Reconstruct the two archives of complete pre-action histories without new rollouts."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import torch
import numpy as np

from path_geometry import episode,TASKS,VARIANTS,DEPTH

ACTOR='95cc37b7206a80ddf1cd6890c95b71652fabf048fad1bb41a540fafec4fad0fd'
ARCHIVE={'StableA-valid':'497ca826ba8e441841e24744c447445751030bea8c3a8fe8bf738f6b837f23c8',
         'StableA-diag':'abea296fda3a284944552f18570617a74effff2843376e9adbddc8f5cdc2f53a'}
FLAGS=['abnormal','assembly_contact_force','oob','success','time_out']


def digest(p):
    with p.open('rb') as f:
        h=sha256()
        while buf:=f.read(1<<20):
            h.update(buf)
    return h.hexdigest()


def one(path,row,bank,cells):
    assert row['sha']==ACTOR and row['factor']==.9 and row['flags']==FLAGS
    assert tuple(row['names'][k] for k in VARIANTS)==TASKS
    d=torch.load(path,map_location='cpu',weights_only=True)
    assert d['row']==row and d['bank']==bank and d['max_error']<=1.e-5
    lengths=np.array(row['length'])
    offsets=d['offsets'].numpy()
    assert row['lane']==list(range(2560)) and not row['excluded']
    np.testing.assert_array_equal(np.diff(offsets),lengths)
    slot=np.array(row['slots'])
    task=cells[slot]%5
    np.testing.assert_array_equal(np.array(VARIANTS)[task],row['task'])
    np.testing.assert_array_equal(d['mesh'].numpy(),np.repeat(row['task'],lengths))
    flags=np.array(row['outcome'],dtype=bool)
    assert flags.all(0).shape==(5,) and flags.any(1).all()
    unsafe=flags[:,:3].any(1)
    failed=unsafe|(~flags[:,3])
    assert (flags[~unsafe&failed,4]).all()
    np.testing.assert_array_equal(failed,d['failed'].numpy())
    np.testing.assert_array_equal(np.repeat(failed,lengths),d['step_failed'].numpy())
    bits,entered,first,pose=episode(d['policy'].numpy(),offsets,failed)
    pose[:,1]+=DEPTH[task]
    err=np.abs(pose-np.array(row['start_xy_z_tilt']))
    assert np.isfinite(err).all()
    return np.column_stack([slot,task,lengths,unsafe+failed.astype(int),bits,entered,first]),err


def report(rows):
    slot,task,t,outcome,bits,entered,first=rows.T
    failed=outcome>0
    n=np.bincount(slot)
    f=np.bincount(slot,weights=failed)
    result={}
    for k,subset in [('all',np.ones(len(slot),bool)),*((v,task==i) for i,v in enumerate(TASKS))]:
        ix=slot[subset]
        assert len(ix)
        b=bits[subset]
        y=failed[subset]
        counts=np.bincount(b+outcome[subset]*8,minlength=24).reshape(3,8)
        assert counts.sum()==len(ix) and counts[0,4:].sum()==0
        by={}
        for mark,cut in [('marked',b>0),('other',b==0),('edge',(b&1)>0),('lost',(b&2)>0)]:
            used=ix[cut&~y]
            keep=n[used]>1
            valid=used[keep]
            by[mark]=dict(success=len(used),failed=int(np.sum(y&cut)),
                          repeats=len(valid),singles=int(sum(~keep)),slots=len(np.unique(valid)),
                          other_failed_rate=float(np.mean(f[valid]/(n[valid]-1))) if len(valid) else None)
        hit=first[subset]>=0
        gaps=t[subset][hit]-first[subset][hit]
        assert (gaps>=1).all()
        result[k]=dict(n=len(ix),slots=len(np.unique(ix)),entered=int(entered[subset].sum()),
                       frames=int(t[subset].sum()),counts=counts.tolist(),groups=by,
                       alert=int(hit.sum()),remaining8=int((gaps>=8).sum()))
    return result


def run(root):
    data={}
    for name,stamp in ARCHIVE.items():
        folder=root/'rollouts'/name
        index=folder/'index.json'
        assert digest(index)==stamp
        z=json.loads(index.read_bytes())
        bank=folder/'bank.pt'
        assert z['bank']==digest(bank) and z['horizon_steps']==375
        cells=torch.load(bank,map_location='cpu',weights_only=True)['cells'].numpy()
        assert len(cells)==8192
        blocks=[]
        delta=[]
        sources={}
        for r in z['trials']:
            path=folder/f"batch-{r['seed']}.pt"
            sources[path.name]=digest(path)
            rows,err=one(path,r,z['bank'],cells)
            blocks.append(rows)
            delta.append(err)
        assert len(sources)==len(blocks)==8
        error=np.concatenate(delta)
        data[name]=dict(index=stamp,bank=z['bank'],inputs=sources,
                        observed_initial_error=np.quantile(error,[.50,.99,1],axis=0).tolist(),
                        summary=report(np.concatenate(blocks)))
    return dict(actor=ACTOR,orders=['clean','timeout','safety'],bits=['edge','lost','entered_and_failed'],
                sources={k:digest(Path(__file__).with_name(k)) for k in ('path_geometry.py','PATH_RULE_CN.md')},
                archives=data)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))
