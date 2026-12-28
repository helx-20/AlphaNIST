"""Matched 0.6 comparisons and changes from native noise, never pooling the two arms."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
from dense_compare import draw_by_task,SEED
from packet_scale_panel import inspect,START,CELLS,spec,digest
from probe_stats import intervals

CODES=('S','P','B','R','D','DB','DRand')


def comparisons(stage):
    assert stage in ('base','all')
    codes=CODES[:4] if stage=='base' else CODES
    pairs=[(codes[i],r) for i in range(len(codes)) for r in codes[:i]]
    assert len(set(pairs))==len(pairs)==(6 if stage=='base' else 21)
    return codes,pairs


def compare(stage,entries,reference,slots,reps=5000):
    codes,pairs=comparisons(stage)
    keys=[START,*list(CELLS)[:len(codes)-1]]
    refs=['start',*codes[1:]]
    assert list(entries)==keys and list(reference)==refs and slots.shape[:2]==(5,5)
    x=np.stack([entries[k]['clean'] for k in keys]+[reference[k]['clean'] for k in refs],-1)
    n=len(keys)
    assert x.dtype==np.bool_ and x.shape==(*slots.shape,2*n)
    s=x.sum((0,1,2))
    draws=draw_by_task(x,slots,reps).mean(0)
    assert draws.shape==(reps,2*n)
    dif={};boot={}
    for l,r in pairs:
        i,j=codes.index(l),codes.index(r)
        label=l+'_'+r
        dif[label]=float(s[i]-s[j])*100/slots.size
        boot[label]=draws[:,i]-draws[:,j]
        change='change_'+label
        dif[change]=dif[label]-float(s[n+i]-s[n+j])*100/slots.size
        boot[change]=boot[label]-(draws[:,n+i]-draws[:,n+j])
    result=intervals(dif,boot,tuple(dif))
    assert result['family']==len(pairs)*2
    return dict(**result,keys=dict(zip(codes,keys,strict=True)),seed=SEED,draws=reps,
                successes=dict(zip(codes,s[:n].tolist(),strict=True)),
                raw=dict(zip(codes,s[n:].tolist(),strict=True)),tests=slots.size)


def compute(root,stage):
    f=Path('packetScaleCheck97'+stage+'.json')
    before=f.read_bytes()
    assert before==(spec.HERE/f.name).read_bytes()
    report,panel,slots=inspect(root,stage,True)
    assert json.loads(before)==json.loads(json.dumps(report,allow_nan=False))
    if stage=='base':
        from packet_panel import collect
        g=Path('packetPoint86.json')
    else:
        from joint_panel import collect
        g=Path('jointPoint86.json')
    native,old,again=collect(root,86)
    assert report['files'][g.name]==digest(g)==digest(spec.HERE/g.name)
    assert json.loads(g.read_bytes())==json.loads(json.dumps(native,allow_nan=False))
    assert np.array_equal(slots,again)
    data=compare(stage,panel,old,slots)
    for (k,key),name in zip(data['keys'].items(),native['order'],strict=True):
        assert report['totals'][key]['success']==data['successes'][k]
        assert native['totals'][name]['success']==data['raw'][k]
        assert name==('s84plain84' if k=='S' else spec.original.key(84,CELLS[key],86))
    if stage=='all':
        p=Path('packetScaleCheck97base.json')
        assert digest(p)==digest(spec.HERE/p.name)
        first=json.loads(p.read_bytes())
        assert all(first['totals'][k]==report['totals'][k] for k in first['order'])
    return dict(**data,source=f.name,sha=hashlib.sha256(before).hexdigest(),slots=37530,stage=stage,
                native=g.name,native_sha=digest(g))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(compute(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))
