"""Source binding, immutable local outputs and separation of the four formal roles."""
from pathlib import Path
import json,os
import torch
from hermite_runtime import FIRST,SECOND,THIRD,PILOT,CODE,CENTER,FITTED,MODEL,POLICY,SEED,split,sha
from hermite_poly import WIDTHS
from hermite_fit import EPOCHS,choose
from hermite_stats import calibration
import numpy as np


def save(file,x):
    file=Path(file)
    tmp=file.with_name(file.name+f'.tmp-{os.getpid()}')
    with tmp.open('xb') as f:
        if file.suffix=='.pt':
            torch.save(x,f)
        else:
            assert file.suffix=='.json'
            f.write(json.dumps(x,sort_keys=True,indent=1,allow_nan=False).encode())
    if file.exists():
        assert sha(file)==sha(tmp),file
    else:
        os.link(tmp,file)
    tmp.unlink()
    return sha(file)


def load(file,pin=None):
    if pin is not None:
        assert sha(file)==pin,file
    if file.suffix=='.pt':
        return torch.load(file,map_location='cpu',weights_only=True)
    assert file.suffix=='.json'
    return json.loads(file.read_bytes())


def partition(index,pilot):
    tag=split(index)
    if not pilot:
        assert tag!='pilot'
        return tag
    assert tag=='pilot'
    return ('train','train','select','calibrate')[index-PILOT]


def source_key(r):
    return {k:r[k] for k in ('index','rank','file','sha','initial','rng','rows')}


def source(out,pilot,full=None):
    inp=out/'inputs.json'
    meta=load(inp)
    assert (meta['version'],meta['center'],meta['policy'])==(CODE,CENTER,POLICY)
    assert meta['mode']==('pilot' if pilot else 'first')
    base,num=(PILOT,4) if pilot else (FIRST,96)
    assert len(meta['records'])==num*2
    units={}
    for n,r in enumerate(meta['records']):
        a,b=base+n//2,n%2
        assert r['role']==split(a) and (r['index'],r['rank'])==(a,b)
        if full is not None:
            assert source_key(r)==source_key(full[a,b])
            assert r['new']==full[a,b]['full']
        units[a,b]=r
    return sha(inp),units


def keys(pilot,tag):
    base,num=(PILOT,4) if pilot else (FIRST,96)
    return [(i,j) for i in range(base,base+num) if partition(i,pilot)==tag for j in (0,1)]


def report_fit(data):
    return dict(history=data['history'],selected=data['selected'],validation=data['validation'],
                scale={k:v for k,v in data['prep'].items() if k not in ('sigma','stats')},
                std=data['prep']['sigma'].tolist())


def training(out,pilot,sig):
    file=out/'net.pt'
    z=load(file)
    assert z['pilot']==pilot and z['inputs']==sig and z['policy']==POLICY
    fit=z['fit']
    epochs=1 if pilot else EPOCHS
    assert [(r['width'],r['epoch']) for r in fit['history']]==[(w,k) for w in WIDTHS for k in range(1,epochs+1)]
    assert fit['selected']==choose(fit['history'])
    assert [(r['index'],r['rank']) for r in z['files']]==keys(pilot,'train')+keys(pilot,'select')
    assert all(r['role']==partition(r['index'],pilot) for r in z['files'])
    for tag,name in [('train','rows'),('select','validation')]:
        n=sum(r['rows'] for r in z['files'] if r['role']==tag)
        assert n==(fit['prep']['rows'] if name=='rows' else fit['validation'])
    assert all(r['replay']<.001 and r['projection']<.001 for r in z['files'])
    return sha(file),z


def sealed(out,pilot,sig):
    pin,data=training(out,pilot,sig)
    file=out/'lock.json'
    r=load(file)
    assert r['inputs']==sig and r['weights']==pin and r['pilot']==pilot
    assert (r['policy'],r['version'],r['center'],r['risk_head'],r['fork_head'])==(POLICY,CODE,CENTER,FITTED,MODEL)
    assert r['training']==report_fit(data['fit']) and r['preparation']==data['files']
    assert [(a['index'],a['rank']) for a in r['calibration']]==keys(pilot,'calibrate')
    assert all(a['replay']<.001 for a in r['calibration'])
    assert r['alpha']==calibration(np.asarray([a['sum'] for a in r['calibration']]))
    return sha(file),r,data['fit']


def touch(out):
    # Check the declared analysis code in the same working directory as its signed manifest.
    pin=os.environ['HERMITE_CODE']
    assert len(pin)==64 and int(pin,16)>0
    target=out/'code.json'
    if not target.exists():
        save(target,dict(code=pin,seed=SEED))
    assert load(target)==dict(code=pin,seed=SEED)
    return pin
