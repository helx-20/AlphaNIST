"""Count time for which two natural suffixes are still alive. No inference on gradient mass."""
import sys,json
from hashlib import sha256
from pathlib import Path
import io
import torch
import numpy as np

OLD='0944b8efbfc3958e4686c9fd8cb01e787fe2c425902a416dde94157d66e6ff62'
BANDS=((1,1),(2,4),(5,8),(9,16),(17,342))


def duration(x):
    assert x.ndim==2 and x.shape[1]==2 and np.issubdtype(x.dtype,np.integer)
    assert (x>0).all() and (x<=342).all()
    joint=x.min(1)
    m=np.stack([np.clip(joint-lo+1,0,hi-lo+1) for lo,hi in BANDS],1)
    assert (m.sum(1)==joint).all()
    return np.r_[len(x),x.sum(0),joint.sum(),m.sum(0),[(joint>=lo).sum() for lo,_ in BANDS]]


def read(jobs,work):
    data=(work/'capacity76formal.json').read_bytes()
    assert sha256(data).hexdigest()==OLD
    r=json.loads(data)
    assert r['source']=='new8' and r['arms'][-1]=='cap32' and r['count']==288
    slots=[(i,k) for i in range(15100,15388) for k in (0,1)]
    assert len(r['records'])==len(slots)
    rows=[]
    for (i,k),v in zip(slots,r['records'],strict=True):
        assert i==v['index'] and k==v['rank']
        tag=('First','Second','Third')[(i-15100)//96]
        path=jobs/f'FzJudge{tag}fz27'/'data/target20/search/SearchGrowplainS74U36'/f'fit-{i}-{k}.pt'
        buf=path.read_bytes()
        assert sha256(buf).hexdigest()==v['file']
        f=torch.load(io.BytesIO(buf),map_location='cpu',weights_only=True)
        masks=[z for z in f['panels'] if z['t']>=352]
        assert [z['t'] for z in masks]==r['times']
        keep=torch.cat([z['use'][:,-1] for z in masks])
        assert len(keep)==v['union'] and int(keep.sum())==v['counts'][-1]
        s=f['steps'][keep].numpy().astype(np.int64)
        rows.append(duration(s))
    z=np.stack(rows)
    total=z.sum(0)
    assert total[0]==sum(v['counts'][-1] for v in r['records'])
    return dict(source=OLD,bands=BANDS,fields=['pairs','original','copy','joint','ticks_by_band_5','reach_by_band_5'],
                total=total.tolist(),blocks=z.reshape(288,2,-1).sum(1).tolist())


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(read(*map(Path,sys.argv[1:])),indent=1,allow_nan=False))
