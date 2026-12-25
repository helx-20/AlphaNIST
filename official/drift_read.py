"""Verify 80k parents, two independent centers, legacy features and post-action evidence."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from drift_order import (NAMES,PARENT,PRECISION,TRAINING,IDENTITY,CHECK,FIT,ACTOR)
from refit_check import Replay
from refit_head import OLD,load_refit,SOURCES
from refit_report import MODEL,HOLD,LOG
from stream_read import sha,locate,inputs,unit,FITTED,PIN,POLICY,NETS,LAW,RISK
from stream_calibration import centers
from stream_report import include
from stream_order import FULL

CODE='1c1dbdd684b6be38049d13905b3ed0390e6a7b8bc274108fea4f8b66c969ec55'
OLD_FORMAL='8fc39ccbd098bc354e31af653f437e89cdedb2fe27ace21436072d48aec8fff8'
VER='fz31'
DIRECTORY=Path('data/target20/search/SearchGrowplainS78U36')


def batch(jobs,kind,label,n):
    return locate(jobs,kind,label,n,VER,CODE,prefix=DIRECTORY)


def read_unit(*args):
    r,z,j,rec=unit(*args,identity=IDENTITY)
    assert r['parent']==PARENT and r['code']==CODE and r['refit']==MODEL
    assert r['precision']==PRECISION and r['precision']['allow_tf32'] is True
    assert r['precision']['full_backward'] is False and 'backward' not in r
    rec.update(precision=r['precision'])
    if r['arm']=='calibrate':
        assert r['rates'] is None
    return r,z,j,rec


def sources(root,work):
    import more_plan
    assert sha(Path(more_plan.__file__).with_name('reach.json'))==PARENT
    assert (POLICY,NETS,LAW,RISK)==TRAINING and more_plan.START==ACTOR and OLD==FITTED
    material,seen,law,head=inputs(root,work)
    assert tuple(head[k] for k in ('actor','nets','law','risk'))==TRAINING
    new=load_refit(work/'refitHead76.pt',MODEL,head,'cpu')
    for name,sig,key,n in [('expand',SOURCES[0],'source',512),('early',SOURCES[1],'records',1024)]:
        path=work/(name+'76formal.json')
        assert sha(path)==sig
        include(seen,json.loads(path.read_bytes())[key],n)
    receipt=work/'refitLog76.json'
    assert sha(receipt)==LOG and sha(work/'refitHold76.json')==HOLD
    meta=json.loads(receipt.read_bytes())
    assert meta['holdout']==new['holdout']==HOLD and meta['head']==MODEL
    assert new['data']==meta['data']['input']
    old=work/'trial76formal.json'
    assert sha(old)==OLD_FORMAL
    prior=json.loads(old.read_bytes())
    assert prior['arms']==['old32','old8','new32','new8']
    assert tuple(prior[k] for k in ('policy','nets','table','risk'))==TRAINING
    assert {int(k):v for k,v in prior['material'].items()}==material
    include(seen,prior['records'],576)
    return material,seen,law,(head,new),prior


def calibration(jobs,work,stage,data,create=False):
    material,seen,law,_,_=data
    assert stage in ('check','run')
    pilot=stage=='check'
    indices=[CHECK] if pilot else list(range(FIT,FIT+16))
    folder,cards=batch(jobs,'Calibrate',stage.title(),len(indices))
    result,record=centers(folder,cards,indices,law,material,seen,pilot,CODE,read_unit,IDENTITY)
    for x in (result,record):
        x.update(precision=PRECISION,parent=PARENT,refit=MODEL)
    stem=work/f'streamCenter76fz31-{stage}'
    path=stem.with_suffix('.pt')
    if create and not path.exists():
        with path.open('xb') as f:
            torch.save(result,f)
    key=sha(path)
    check=torch.load(path,map_location='cpu',weights_only=True)
    for a,b in zip(check.pop('centers'),result['centers'],strict=True):
        assert torch.equal(a,b)
    assert check==record and sha(path)==key
    obj=dict(**record,sha=key)
    if create:
        return obj
    raw=stem.with_suffix('.json')
    assert json.loads(raw.read_bytes())==json.loads(json.dumps(obj,allow_nan=False))
    return dict(sha=key,receipt=sha(raw),indices=indices,mass=record['mass'],inner=record['inner'])


class Review(Replay):
    names=NAMES
    layout=((32,0),(8,1),(8,2),(8,3))

    def __init__(self,rates):
        super().__init__()
        self.rates=np.asarray(rates,dtype=float)
        assert self.rates.shape==(4,) and np.isfinite(self.rates).all() and (self.rates>0).all()

    def validate(self,z,pool,h,d,w):
        full=z['scores'].numpy()
        assert full.shape==(FULL,4) and np.isfinite(full).all()
        forecast=h[:,[0,1,1,1]]*w[:,None]**2-self.rates*d[:,[0,1,1,1]]
        np.testing.assert_allclose(forecast,full[pool],rtol=2.e-12,atol=1.e-7)
        return full


if __name__=='__main__':
    torch.set_num_threads(2)
    jobs,root,work=map(Path,sys.argv[1:-1])
    stage=sys.argv[-1]
    data=sources(root,work)
    if stage=='run':
        calibration(jobs,work,'check',data)
    print(json.dumps(calibration(jobs,work,stage,data,True),allow_nan=False,indent=1))
