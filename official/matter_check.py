"""Audit the startup path without inferring asset identity from a coincident numeric coefficient."""
from hashlib import sha256
from pathlib import Path
import sys,json
import numpy as np
import torch
from matter_replay import LANES,DESIGN,BASE,digest
from case_card import value

CODE='b63c841f38d19763cfe749e8a27a0655ec3aaa6142dc0cadf1b760e68b23d049'


def summarize(t):
    assert t.dtype==torch.float32 and t.isfinite().all() and (t>=0.).all()
    return dict(shape=list(t.shape),lo=t.min().item(),hi=t.max().item(),distinct=t.unique().numel(),
                sha=sha256(t.numpy().tobytes()).hexdigest())


def indices(terms,raw):
    masks={}
    for z in terms:
        key=z['asset']
        assert key not in masks and torch.equal(z['flat'],raw)
        m=z['map']
        if m is None:
            continue
        assert m.shape==z['selected'].shape and len(m)==LANES and m.dtype==torch.int64
        assert m.min()>=0 and m.max()<len(raw)
        assert torch.equal(raw[m],z['selected'])
        mask=torch.zeros_like(raw,dtype=torch.bool)
        mask[m]=True
        masks[key]=mask
    return masks


def review(root,version='a',g=0):
    assert len(version)==1 and version in 'abcd' and g in (0,1)
    file=root/'case120matter'/('pilot'+version+'.pt')
    name='five-matter120pilot'+version+'-8741'
    log=Path(name+'.log')
    sig=digest(file)
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {name} {g}')==lines.count(f'MECH_FINISH {name} {sig}')==1
    assert lines.count('MECH_SAVED pilot 1 '+sig)==1
    data=torch.load(file,map_location='cpu',weights_only=True)
    assert data['source']==digest(BASE/'matter_replay.py')==CODE
    assert data['design']==digest(root/'case120switch'/'designa.pt')==DESIGN
    assert data['phase']=='pilot'
    history=data['history']
    assert lines.count(f'MAT_STEPS {len(history)} 160')==1
    stages=[]
    last=None
    for prev,now in history:
        key=now['asset']
        assert prev['asset']==key and prev['limits']==now['limits']
        assert (prev['map'] is None)==(now['map'] is None)
        gap=None if last is None else int((prev['flat']!=last).sum())
        n=int((now['flat']!=prev['flat']).sum())
        mask=indices([now],now['flat'])
        sel=now['selected']
        changed=int((sel!=prev['selected']).sum())
        assert f"MAT_EVENT {key} {n} {tuple(sel.shape)} {float(sel.min())} {float(sel.max())}" in lines
        extra=None
        if mask:
            assert torch.equal(prev['map'],now['map'])
            assert torch.equal(prev['flat'][prev['map']],prev['selected'])
            extra=int(((now['flat']!=prev['flat'])&~mask[key]).sum())
        stages.append(dict(asset=key,limits=now['limits'],changed=n,selected=changed,
                           extra=extra,before=summarize(prev['selected']),after=summarize(sel),gap=gap))
        last=now['flat']
    details=[]
    for label in ('base','reset','end'):
        stage=data[label]
        terms=stage['coefficients']
        raw=terms[0]['flat']
        gap=None if last is None else int((raw!=last).sum())
        last=raw
        assert raw.ndim==1
        mats=stage['materials']
        bind=stage['binding']
        bodies=stage['body']
        assert mats.shape==(LANES,14,3) and bind.shape==mats.shape[:2] and bodies.shape==raw.shape
        valid=bind>=0
        assert bind[valid].max()<len(raw)
        mapped=bind[valid]
        masks=indices(terms,raw)
        overlaps={a+'_'+b:int((ma&mb).sum()) for a,ma in masks.items() for b,mb in masks.items() if a<b}
        tab={t['asset']:dict(limits=t['limits'],values=summarize(t['selected'])) for t in terms}
        for k,m in masks.items():
            select=torch.zeros_like(valid)
            select[valid]=m[mapped]
            affected=torch.where(select.any(0))[0]
            own=[int((select[:,j]).sum()) for j in affected]
            tab[k].update(mapped=m.sum().item(),columns=affected.tolist(),worlds=own,by_body=bodies[m].unique().numel())
            if select.any():
                tab[k]['solver']=summarize(mats[:,:,0][select])
                tab[k]['solver_mismatch']=int((mats[:,:,0][select]!=raw[bind[select]]).sum())
        diff=(mats[:,:,0][valid]!=raw[mapped]).sum().item()
        details.append(dict(stage=stage['where'],raw=summarize(raw),materials=summarize(mats),
                    invalid=(~valid).sum().item(),first=mats[0,:,0].tolist(),same=(mats==mats[:1]).all().item(),
                    diff=diff,gap=gap,assets=tab,overlap=overlaps))
    return dict(source=sig,file=digest(log),command=CODE,version=version,gpu=g,design=DESIGN,
                history=stages,stages=details)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(value(review(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))),indent=2,allow_nan=False))
