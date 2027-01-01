"""CPU only. Reconstruct within-method Gram matrices for individual policy changes."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np

SOURCES = {'base': '882741c8c68554623ce041b34f6b105458007363794e6011b57c54ba4b7e7d4e',
           'both': 'dc5ee3ed63c48f36a1684b3eccb3ffb93fb208319c6064ef1cbe59e5a7fc3bc6'}
METHODS = ['same', 'fresh', 'four', 'mix', 'phase', 'minimum', 'global', 'prefix']
WIDTH = 1749136


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inputs(root, arm):
    src = root / ('cleanShadow' + arm.title() + 'Formal130.json')
    assert digest(src) == SOURCES[arm]
    d = json.loads(src.read_bytes())
    assert d['method'] == arm and d['count'] == 24 and d['methods'] == METHODS
    assert d['tag'] == 'Shadow130Formal'+arm.title()+'d'
    return d


def check(g, rec, n=24):
    assert g.shape == (8, 2*n, 2*n) and np.isfinite(g).all()
    assert np.allclose(g,g.transpose(0,2,1), rtol=1e-12, atol=1e-13)
    assert (np.diagonal(g,axis1=1,axis2=2)>0).all()
    assert np.linalg.eigvalsh(g).min() > -1e-11
    x = g.reshape(8,n,2,n,2)
    avg = x.mean((2,4))
    within = 0.5*np.einsum('kimij,m,j->ki', x, [1.,-1.], [1.,-1.])
    target = np.asarray(rec['gram'][1])
    w = np.asarray(rec['within'][1])
    assert target.shape == (n,8,n,8) and w.shape == (n,8)
    assert np.allclose(avg, np.einsum('ikjk->kij',target), rtol=1e-10, atol=1e-12)
    assert np.allclose(within,w.T,rtol=1e-10,atol=1e-12)


def make(folder, meta):
    import torch
    torch.set_num_threads(4)
    data = {'sources':SOURCES,'methods':METHODS,'change':{}}
    for arm in SOURCES:
        d=inputs(meta,arm)
        for start in [64,0]:
            z=torch.empty(8,48,WIDTH,dtype=torch.float32,device='cpu')
            for i in range(24):
                p=folder/d['tag']/f'pair-{i}-{start}.pt'
                assert digest(p) == d['files'][p.name]
                a=torch.load(p,map_location='cpu',weights_only=True)
                assert a.shape==(2,8,2,WIDTH) and a.dtype==z.dtype
                z[:,2*i:2*i+2].copy_(a[:,:,1].transpose(0,1))
                del a
            g=torch.zeros(8,48,48,dtype=torch.float64)
            for off in range(0,WIDTH,32768):
                v=z[:,:,off:off+32768].double()
                g.baddbmm_(v,v.transpose(1,2))
            del z
            check(g.numpy(),d['windows'][str(start)])
            data['change'][arm+str(start)]=g.tolist()
            print('verified',arm,start,flush=True)
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('meta',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    out=make(a.folder,a.meta)
    with a.output.open('x') as f:
        json.dump(out,f,separators=(',',':'),allow_nan=False)
