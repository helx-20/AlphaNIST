"""Two independent centers fitted on complete episodes born in a 64-step window."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from cycle_rollout import DIM
from stream_read import inputs,locate,unit,sha,CODE,POLICY,LAW,NETS,RISK,FITTED,PIN


def compute(jobs,root,work,stage):
    assert stage in ('check','run')
    pilot=stage=='check'
    indices=[12900] if pilot else list(range(12000,12016))
    folder,cards=locate(jobs,'Calibrate',stage.title(),len(indices))
    material,seen,law,_=inputs(root,work)
    if not pilot:
        p=json.loads((work/'streamCenter76fz20-check.json').read_bytes())
        assert p['code']==CODE and p['indices']==[12900] and len(p['records'])==2
        seen.update(r['rng'] for r in p['records'])
        assert len(seen)==290
    return centers(folder,cards,indices,law,material,seen,pilot,CODE,unit,(POLICY,NETS,LAW,RISK))


def centers(folder,cards,indices,law,material,seen,pilot,code,read_unit,identity):
    assert len(indices)==(1 if pilot else 16)
    actor,nets,table,risk=identity
    records=[]
    means=torch.zeros((2,DIM),dtype=torch.double)
    mass=np.zeros(2)
    for index in indices:
        for rank in range(2):
            r,z,j,rec=read_unit(folder,index,rank,'calibrate',law,material,seen,cards)
            assert r['proof']==[] and r['center'] is None and not r['union'] and r['early']==0 and r['decision']=='0'*64
            assert int(j.window.sum())==rec['new']
            length=j.clocks(j.window)
            w=j.weight[j.slot[j.window]].astype(np.float64)
            m=float(w@length)
            assert int(length.sum())==r['steps'] and abs(m-r['mass'])<1.e-7
            g=z['gradient']
            assert g.dtype==torch.double and g.shape==(DIM,) and g.isfinite().all() and g.norm()>0
            k=rank if pilot else int(index>=indices[8])
            means[k]+=g
            mass[k]+=m
            rec.update(steps=r['steps'],center=k,mass=m,norm=g.norm().item())
            records.append(rec)
    assert (mass>0).all()
    means/=torch.from_numpy(mass)[:,None]
    assert len(records)==2*len(indices)
    values=dict(actor=actor,table=table,nets=nets,risk=risk,head=FITTED,pin=PIN,code=code,indices=indices,
                material=material,records=records,mass=mass.tolist(),inner=(means@means.T).tolist())
    return dict(**values,centers=list(means.unbind())),values


def build(jobs,root,work,stage):
    result,record=compute(jobs,root,work,stage)
    p=work/f'streamCenter76fz20-{stage}.pt'
    if not p.exists():
        with p.open('xb') as f:
            torch.save(result,f)
    check=torch.load(p,map_location='cpu',weights_only=True)
    for a,b in zip(check.pop('centers'),result['centers'],strict=True):
        assert torch.equal(a,b)
    assert check==record
    print(json.dumps(dict(**record,sha=sha(p)),indent=1,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(2)
    build(*map(Path,sys.argv[1:-1]),sys.argv[-1])
