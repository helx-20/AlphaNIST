"""Select persistent first-action mechanical faults using all physical slots and no policy outcomes."""
from pathlib import Path
import json,os,sys,hashlib
import numpy as np
from initial_screen import BANKS,SEEDS,STREAMS,KEYS,LANES,BLOCK,N,INIT,data,digest


def classify(y):
    assert y.ndim==5 and y.shape[0]==2 and y.shape[2:]==(2,3,6)
    assert y.dtype==bool and not y[...,0].any() and not y[...,5].any()
    mech=y[...,1]|y[...,2]
    arm=mech[:,:,:,(0,2)].transpose(1,0,2,3).reshape(len(y[0]),8)
    raised=mech[:,:,:,1].transpose(1,0,2).reshape(len(y[0]),4)
    return arm.all(1),arm.sum(1),raised.sum(1)


def draw(cells,seed,bad,per=BLOCK):
    import torch
    assert cells.device.type=='cpu' and bad.dtype==torch.bool and bad.shape==cells.shape
    g=torch.Generator().manual_seed(seed)
    extra=torch.Generator().manual_seed(130000000+seed)
    orig=[]
    parts=[]
    for task in range(5):
        pool=torch.where(cells%5==task)[0]
        keep=pool[~bad[pool]]
        assert len(keep)>0
        pick=pool[torch.randint(len(pool),(per,),generator=g)]
        orig.append(pick.clone())
        ix=bad[pick]
        if ix.any():
            pick[ix]=keep[torch.randint(len(keep),(int(ix.sum()),),generator=extra)]
        parts.append(pick)
    before,after=torch.cat(orig),torch.cat(parts)
    assert torch.equal(before!=after,bad[before]) and not bad[after].any()
    assert torch.equal(cells[before]%5,cells[after]%5)
    return before,after


def build(root,a,b,out):
    import torch
    torch.set_num_threads(2)
    raw=[torch.load(p,weights_only=True,map_location='cpu') for p in (a,b)]
    assert raw[0]['engine']==raw[1]['engine'] and raw[0]['engine']['solver'] and raw[0]['engine']['skip']
    for j,z in enumerate(raw):
        assert z['part']==j and z['order']==STREAMS[j] and z['flags']==KEYS
        assert z['collector']==digest(Path(__file__).with_name('initial_screen.py')) and z['banks']==BANKS
        assert list(sorted(z['rows']))==list(range(6))
    cert=dict(source=[digest(p) for p in (a,b)],engine=raw[0]['engine'],collector=raw[0]['collector'],
              rule=digest(__file__),order=STREAMS,flags=KEYS,banks=BANKS,rows=[])
    masks=[]
    for k,seed in enumerate(SEEDS):
        n=N if k==0 else INIT
        c=data(root,k)['cells']
        y=np.stack([x['rows'][k].numpy() for x in raw])
        assert y.shape==(2,n,2,3,6)
        bad,events,moved=classify(y)
        task=c.numpy()%5
        r=dict(seed=seed,n=n,keep=n-int(bad.sum()),drop=int(bad.sum()),
               task=np.bincount(task[bad],minlength=5).tolist(),tag=np.bincount(c.numpy()[bad]//5,minlength=7).tolist(),
               mechanical=np.bincount(events,minlength=9).tolist(),raised=np.bincount(moved[bad],minlength=5).tolist(),
               flags=y.sum((0,1,2)).tolist(),mask=hashlib.sha256(bad.tobytes()).hexdigest())
        masks.append(torch.from_numpy(bad))
        if k:
            picks=[draw(c,seed+i,masks[-1]) for i in range(8)]
            r.update(replaced=[int((u!=v).sum()) for u,v in picks],
                     paired=hashlib.sha256(torch.cat([v for _,v in picks]).numpy().tobytes()).hexdigest())
        print(k,r['drop'],r['task'],r['raised'],r.get('replaced'),flush=True)
        cert['rows'].append(r)
    out.mkdir(exist_ok=False)
    for i,m in enumerate(masks):
        with (out/('mask%d.bin'%i)).open('xb') as f:f.write(m.numpy().tobytes())
    with (out/'screen130.json').open('x') as f:json.dump(cert,f,sort_keys=True,indent=2)
    print('SEALED',digest(out/'screen130.json'),flush=True)


def read(folder,k,sig):
    import torch
    p=folder/'screen130.json'
    assert digest(p)==sig
    z=json.loads(p.read_bytes())
    assert z['rule']==digest(__file__) and z['collector']==digest(Path(__file__).with_name('initial_screen.py'))
    assert z['banks']==list(BANKS)
    r=z['rows'][k]
    assert r['seed']==SEEDS[k]
    f=folder/('mask%d.bin'%k)
    assert digest(f)==r['mask']
    x=np.fromfile(f,dtype=np.uint8)
    assert x.shape==(r['n'],) and x.max()<=1 and int(x.sum())==r['drop']
    return torch.from_numpy(x.astype(bool)),r


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
