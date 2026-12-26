"""Read probe records by digest. No simulator, policy inference or re-execution."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import torch
from action_samples import ACTOR, TABLE, SOURCE, NAMES, PANEL, MODES, digest, read


def columns(z):
    fields=z['events']
    def cat(k):
        return torch.cat([x[k] for x in fields]).numpy()
    p=cat('policy')
    width=cat('width')
    eps=cat('eps')
    action=cat('act')
    mu=cat('mu')
    sd=cat('sd')
    # Action metadata are pre-clip; the innovation used for fitting is the native draw.
    np.testing.assert_allclose(action,mu+eps*sd,rtol=1.e-6,atol=1.e-6)
    np.testing.assert_array_equal((eps[:,0]==eps[:,1]).all(1),width==0)
    assert p.shape==(len(width),150) and (cat('ages')>=8).all()
    item=dict(width=width,policy=p.astype(float),age=cat('ages'),task=cat('task'),
              prob=cat('risk').astype(float),mu=mu[:,0].astype(float),
              value=cat('value').astype(float),eps=eps.astype(float),
              success=(z['outcome'].numpy()==0).astype(float))
    if 'boundary' in fields[0]:
        left=np.concatenate([np.full(len(x['ages']),x['left']) for x in fields])
        item.update(left=left,boundary=cat('boundary').astype(float),steps=z['steps'].numpy())
    return item


def merge(rows):
    assert len(rows) and all(set(z)==set(rows[0]) for z in rows)
    return {k:np.concatenate([z[k] for z in rows]) for k in rows[0]}


def batches(jobs,category):
    assert category in ('probe','boot')
    src=Path(category+'Samples85.json')
    obj=json.loads(src.read_bytes())
    cal=category=='boot'
    assert (obj['kind'],obj['actor'],obj['table'],obj['source'])==(category,ACTOR,TABLE,SOURCE)
    assert len(obj['blocks'])==(96 if cal else 384)
    for j,r in enumerate(obj['blocks']):
        i=r['index']
        assert i==(31000 if cal else 30100)+j and r['mode']==('middle' if cal else MODES[j%4])
        base=jobs/('Boot85Formala' if cal else 'Act85v1'+NAMES[j//96])/PANEL
        table=[]
        for rank,(commit,stamp,n) in enumerate(r['raw']):
            f=base/f'block-{i}-{rank}.json'
            assert digest(f)==commit and json.loads(f.read_bytes())['file']==stamp
            z=read(base/f'fit-{i}-{rank}.pt',stamp)
            card=columns(z)
            assert len(card['success'])==n
            table.append(card)
        assert len(table)==2
        b=merge(table)
        if not cal:
            s=np.asarray(r['sums'])
            assert s[:,:,0].sum()==len(b['age']) and s[:,:,4].sum()==(1-b['success'][:,0]).sum()
        yield b


def identity(category):
    return dict(actor=ACTOR,table=TABLE,source=digest(Path(category+'Samples85.json')))
