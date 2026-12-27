"""Temporary single-trajectory features for fitting only. Never cache a label as a predictor."""
import sys,os,shutil,json,time
from pathlib import Path
import torch
from sensitivity_read import (CACHE,PARTS,WIDTH,folder,checked,staging,verified,digest,
                              PLAN,SOURCE,receipt,fingerprint)
from sensitivity_model import offsets,features,standardized,DIM,risk

FITTING=('first','second')
PATH=CACHE/'state1'
CALIBRATION=8


def prepare():
    torch.set_num_threads(4)
    os.umask(0o077)
    PATH.mkdir(mode=0o700,parents=True,exist_ok=True)
    assert PATH.resolve()==PATH and PATH.stat().st_uid==os.getuid()


def indexmeta(base,w,part,pos):
    assert part in FITTING and 0<=pos<128
    i=PARTS[part][1]+pos//2
    r=pos%2
    file=folder(base,part)/f'one-{i}-{r}.json'
    info=staging(w,file,PARTS[part][0],360)
    checked(info,i,r)
    return i,r,info['file']


def raw(base,w,part,pos):
    i,r,sha=indexmeta(base,w,part,pos)
    z=verified(base,part,i,r,sha)
    length=z['steps'].long()
    a=z['data']
    _,lane,age,_=offsets(length,len(a))
    task=z['task'].long()[lane]
    return z,lane,age,task,sha


def norm(base,w):
    """State standardization only, on the first 4 paired batches in each fitting half."""
    s=torch.zeros(2,DIM,dtype=torch.double)
    n=0
    inputs=[]
    for part in FITTING:
        for pos in range(CALIBRATION):
            z,lane,t,task,sha=raw(base,w,part,pos)
            x=features(z['data'][:,:161],t,task)
            n+=len(x)
            for block in x.split(32768):
                b=block.double()
                s[0]+=b.sum(0)
                s[1]+=b.square().sum(0)
            inputs.append(sha)
            del x,z
    mean=s[0]/n
    sd=(s[1]/n-mean.square()).clamp_min(1.e-10).sqrt()
    v=torch.stack([mean,sd]).float()
    assert v.isfinite().all() and (v[1]>0).all()
    stamp=receipt(w/'sensitivityScale88.json',
                  dict(inputs=inputs,stats=v.tolist(),rows=n,plan=PLAN,source=SOURCE,stamp=fingerprint([v])))
    print('NORMALIZATION',n,stamp,flush=True)


def scaler(w,dev='cpu',index=None):
    file=w/'sensitivityScale88.json'
    a=json.loads(file.read_bytes())
    assert (a['plan'],a['source'])==(PLAN,SOURCE)
    v=torch.tensor(a['stats'],dtype=torch.float32)
    assert v.shape==(2,DIM) and fingerprint([v])==a['stamp']
    if index is not None:
        c=[k for part in FITTING for k in index[part]['records'][:CALIBRATION]]
        assert [r['raw'] for r in c]==a['inputs'] and sum(r['rows'] for r in c)==a['rows']
    return v.to(dev),digest(file)


def source_stamp():
    return {name:digest(Path(__file__).with_name('sensitivity_'+name+'.py'))
            for name in ('read','model','cache')}


def persist(path,record):
    assert path.parent==PATH and not path.exists()
    t=path.with_name(path.name+f'.{os.getpid()}.writing')
    assert shutil.disk_usage(PATH).free>10*2**30
    with t.open('xb') as f:
        torch.save(record,f)
    os.link(t,path)
    t.unlink()
    return digest(path)


def cached(part,pos):
    assert part in FITTING and 0<=pos<128
    return PATH/f'{part}-{pos:03d}.pt'


def encode(base,w,part,lo=0,step=1):
    v,stamp=scaler(w)
    for pos in range(lo,128,step):
        file=cached(part,pos)
        meta=file.with_suffix('.json')
        if file.exists() and meta.exists():
            m=json.loads(meta.read_bytes())
            assert (m['source'],m['stats'],m['original'])==(source_stamp(),stamp,indexmeta(base,w,part,pos)[2])
            assert digest(file)==m['data']
            continue
        z,lane,age,task,sha=raw(base,w,part,pos)
        a=z['data']
        x=standardized(a[:,:161],age,task,v).contiguous()
        f=(z['label']>0).float()[lane]
        p=risk(a)
        eps=a[:,161:].contiguous()
        assert x.isfinite().all() and eps.isfinite().all() and p.isfinite().all()
        record=dict(x=x,p=p,eps=eps,failed=f,original=sha,steps=z['steps'],slot=z['slot'])
        if file.exists():
            # Recover only if an interrupted write matches the independently rebuilt tensors.
            prev=torch.load(file,weights_only=True,map_location='cpu',mmap=True)
            assert prev.keys()==record.keys() and prev['original']==sha
            assert all(torch.equal(record[k],prev[k]) for k in record if k!='original')
            data=digest(file)
        else:
            data=persist(file,record)
        receipt(meta,dict(source=source_stamp(),original=sha,part=part,pos=pos,stats=stamp,data=data,rows=len(x)))
        if pos%16==lo:
            print('CACHE',part,pos,len(x),flush=True)
        del record,x,p,eps,z,a
    print('CACHE_OK',part,lo,step,flush=True)


def inspected(part,pos,inputs,stamp,rehash=True):
    file=cached(part,pos)
    meta=json.loads(file.with_suffix('.json').read_bytes())
    assert (meta['part'],meta['pos'],meta['source'],meta['stats'])==(part,pos,source_stamp(),stamp)
    src=inputs[part]['records'][pos]
    assert (meta['original'],meta['rows'])==(src['raw'],src['rows'])
    if rehash:
        assert digest(file)==meta['data']
    z=torch.load(file,weights_only=True,mmap=True,map_location='cpu')
    assert z['original']==src['raw'] and z['x'].shape==(src['rows'],DIM) and z['x'].dtype==torch.float16
    assert z['p'].shape==z['failed'].shape==(src['rows'],) and z['eps'].shape==(src['rows'],8)
    assert z['steps'].shape==z['slot'].shape==(WIDTH,)
    return z,meta['data']


if __name__=='__main__':
    prepare()
    mode=sys.argv[1]
    base=Path(sys.argv[2])
    if mode=='norm':
        norm(base,Path.cwd())
    else:
        assert mode in FITTING
        encode(base,Path.cwd(),mode,*[int(a) for a in sys.argv[3:]])
