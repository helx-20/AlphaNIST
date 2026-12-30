"""Compare a no-arm-motion first tick with an isolated change of starting arm pose.

The policy and environment task are never trained or modified here. Join the
training sweep by source slot and order. Join the evaluation sweep by bank,
batch and lane, preserving multiplicity. Export only case aliases and counts.
"""
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch,sys,json
from case_lift_check import verify,MODES,ARMS,digest
from case_mechanics import STREAMS,LANES
from case_train_check import read
from case_original import collect
from case_pad_check import screen,geometry,summary
HERE=Path(__file__).resolve().parent


def block(data,k,order,mode):
    rows=[q for q in data if q[:2]==(k,order) and q[3]==mode]
    assert [v[2] for v in rows]==list(range(8 if k else 107))
    go=np.concatenate([r[5] for r in rows])
    slots=np.concatenate([r[4] for r in rows])[go]
    ids=np.tile(np.arange(LANES),len(rows))[go]
    idx=np.arange(len(slots)) if k else slots.argsort()
    def merge(key):
        return np.concatenate([np.stack([v[key] for v in r[6]],1) for r in rows])[go][idx]
    return dict(slot=slots[idx],lane=ids[idx],flags=merge('flags'),force=merge('force'),
                p=merge('p'),post=merge('post'))


def transitions(flags,force):
    assert flags.shape==force.shape and flags.shape[-1]==3
    code=(flags.astype(int)*np.array([4,2,1])).sum(-1)
    cnt=np.bincount(code.ravel(),minlength=8)
    assert cnt.sum()==flags.size//3
    return dict(bin=cnt.tolist(),max_N=force.reshape(-1,3).max(0).tolist(),
                alerts=flags.reshape(-1,3).sum(0).tolist(),
                exposed=(flags.reshape(len(flags),-1,3).any(1)).sum(0).tolist())


def row(ix,flag,val):
    y=flag[ix].reshape(-1,3)
    f=val[ix].reshape(-1,3)
    return dict(alerts=y.sum(0).tolist(),triggers=[''.join('1' if a else '0' for a in s) for s in y],
                peak=f.max(0).tolist(),low=f.min(0).tolist())


def train(root,data,ge,pads):
    old,cert,b=read(root,'formal','b')
    records=[block(data,0,o,m) for o in STREAMS for m in MODES]
    for prev,q in zip(old,records):
        for item in ('slot','lane'):
            np.testing.assert_array_equal(prev[item],q[item])
        cols=[0,1,2,9,10,11,12]
        np.testing.assert_array_equal(prev['start'][:,cols],q['p'][:,0,cols])
    values=np.stack([q['force'] for q in records],1)
    flags=np.stack([q['flags'] for q in records],1)
    assert flags.shape==(262144,4,3,6)
    force=flags[:,:,:,2]
    seen=np.stack([x['y'][:,2] for x in old],1)
    rows={}
    for j,i in enumerate(np.flatnonzero(seen.any(1))):
        rows['T%02d'%(j+1)]=dict(**row(i,force,values),first=int(seen[i].sum()))
    assert len(rows)==18
    both=force[:,:,0]&force[:,:,2]
    others=force.any((1,2))&~seen.any(1)
    cells=b['cells'].numpy()
    dep=screen(b['state'].numpy(),cells,ge)
    table=summary(cells,dep,dict(first=seen.any(1),all4=seen.all(1),original_both=both.any(1),
                                 all8=both.all(1),raised=force[:,:,1].any(1)))
    return dict(table=table,rows=rows,events=transitions(force,values),added_cases=int(others.sum()),
                old_new_disagree=[int((seen!=x).sum()) for x in force.transpose(2,0,1)],
                alarms=flags.sum((0,1)).tolist())

def evaluate(root,data,pads,cert):
    z,origin=collect(root)
    g=z['slotid'].ravel()
    flat=np.arange(len(g))
    attr=z['a'].reshape(-1,14)
    n=z['n'].reshape(-1,14)
    first=(attr[:,6]==1)&(n[:,6]==1)
    ids=(attr[:,6]>0).cumsum()
    grp=[]
    from case_lift import SEEDS
    for k,seed in enumerate(SEEDS):
        assert cert['banks'][k+1]==digest(root/'fiveBanks'/str(seed)/'bank.pt')
        rows=[block(data,k+1,seed,m) for m in MODES]
        for x in rows:
            np.testing.assert_array_equal(x['slot'],z['slot'][k].ravel())
            np.testing.assert_array_equal(x['lane'],np.tile(np.arange(LANES),8))
        grp.append([np.stack([x[t] for x in rows],1) for t in ('force','flags')])
    values,flags=(np.concatenate(v) for v in zip(*grp))
    assert flags.shape==(102400,2,3,6)
    force=flags[:,:,:,2]
    reports=[]
    for b in pads['evaluation']['rows']:
        idx=flat[first&np.isin(ids,b['examples'])]
        assert len(idx)==len(b['examples']) and len(np.unique(g[idx]))==1
        mask=g==g[idx[0]]
        assert mask.sum()==b['attempts'] and first[mask].sum()==len(idx)
        reports.append(dict(**row(mask,force,values),case=b['case_id'],trials=b['examples'],
                       seen=int(mask.sum()),orig=int(len(idx))))
    assert sum(v['orig'] for v in reports)==35
    return dict(origin=origin,all=transitions(force,values),first=transitions(force[first],values[first]),
                rows=reports,alarms=flags.sum((0,1)).tolist())


def analyse(root,lab,ver):
    data,cert=verify(root,lab,'formal',ver)
    ge=geometry(lab)
    label=HERE/'casePads119.json'
    pads=json.loads(label.read_bytes())
    a=train(root,data,ge,pads)
    for i,v in enumerate(a['table']['levels']['0.0']['same']):
        assert v[:3]==pads['training']['report']['levels']['0.0']['same'][i][:3]
    b=evaluate(root,data,pads,cert)
    return dict(proof=cert,screen=digest(label),order=list(ARMS),modes=list(MODES),
                training=a,evaluation=b)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(analyse(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]),sort_keys=True,allow_nan=False))
