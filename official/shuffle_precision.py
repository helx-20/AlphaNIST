"""Pre-collection precision sensitivity from prior control and head whole-rollout gradients."""
import hashlib,json,sys,math
from pathlib import Path
import numpy as np
import torch

SOURCE='02c3ad81739abe81c9cb63a006e6653afb48a4800f72b53f1d8ee766bfb097ad'
SIZE=1749136


def read(jobs,records,arm,part):
    name=['First','Second'][part]
    root=jobs/('Fz'+arm.capitalize()+name+'fz16')/'data/target20/search/SearchGrowplainS74U36'
    out=torch.empty(64,SIZE)
    for i in range(64):
        doc=records[arm][64*part+i]
        assert doc['index']==6000+64*part+i
        f=root/f"gradient-{doc['index']}.pt"
        assert hashlib.sha256(f.read_bytes()).hexdigest()==doc['sha']
        a=torch.load(f,map_location='cpu',weights_only=True)['original']
        assert a.dtype==torch.float32 and a.shape==(SIZE,) and torch.isfinite(a).all()
        out[i].copy_(a)
    return out


def centered(c,h):
    # Per-arm influence contributions for [E||h-Ec||² - Var(c)] / Var(c).
    a=torch.zeros((3,len(c)),dtype=torch.double)
    for u,v in zip(c.split(16384,1),h.split(16384,1)):
        x,y=u.double(),v.double()
        center=x.mean(0)
        x=x-center
        y=y-center
        a[0]+=x.square().sum(1)
        a[1]+=y.square().sum(1)
        a[2]+=(x*y.mean(0)).sum(1)
    return a.numpy()


def expected(z):
    assert z.ndim==3 and z.shape[1]==3 and np.isfinite(z).all()
    s,_,n=z.shape
    vc,eh,drift=z.transpose(1,0,2)
    v=vc.mean()
    factor=eh.mean()/v
    x=(factor*(vc-vc.mean(1,keepdims=True))+2*drift)/v
    y=(eh-eh.mean(1,keepdims=True))/v
    assert np.allclose(x.mean(1),0.,atol=1.e-9)
    a,b=np.array([t.var(1,ddof=1).mean() for t in (x,y)])**.5
    r=(x*y).sum()/(s*(n-1)*a*b)
    assert 0<a and 0<b and -1<=r<=1
    def half(corr):
        return 1.96*math.sqrt(max(0.,a*a+b*b-2*corr*a*b)/(n*s))
    out={str(p):half(p) for p in [0,.5,.9,.99,.999,1.]}
    out['previous']=half(r)
    assert np.isclose(out['previous'],1.96*np.sqrt((y-x).var(1,ddof=1).mean()/(n*s)))
    return dict(sd_control=a,sd_head=b,empirical_r=r,plug_in=factor-1,
                required_r=(a*a+b*b-n*s*(.005/1.96)**2)/(2*a*b),half=out)


def run(jobs):
    f=jobs.parent/'NIST-official'/'whole76formal.json'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==SOURCE
    records=json.loads(f.read_bytes())['files']
    raw=[centered(read(jobs,records,'control',i),read(jobs,records,'head',i)) for i in range(2)]
    return dict(source=SOURCE,estimate=expected(np.stack(raw)),parts=[x.tolist() for x in raw])


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))
