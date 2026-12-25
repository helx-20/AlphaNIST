"""Validate identities and open training-only reference arrays, keeping fit and held-out inputs separate."""
import hashlib,json
import numpy as np

GATE='4f48573e8a609015b24c535b7f6a69519e93d16263a063c0c59da34b700273da'
TAGS=('fit','review','holdout')
SIZE=262144
COLUMNS=('block','slot','steps','values')


def sha(path):
    with path.open('rb') as raw:
        h=hashlib.sha256()
        for chunk in iter(lambda:raw.read(1048576),b''):
            h.update(chunk)
        return h.hexdigest()


def stamp(a):
    return hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()


class Data:
    def __init__(self,work,pin):
        f=work/'slotTrial80.json'
        g=work/'moment76both.json'
        a=work/'slotSample80.npz'
        assert sha(f)==pin and sha(g)==GATE
        self.meta=json.loads(f.read_bytes())
        self.gate=json.loads(g.read_bytes())
        assert self.meta['gate']==GATE and sha(a)==self.meta['sample']
        assert all(self.meta[k]==self.gate[k] for k in ('policy','center'))
        assert self.meta['law']==self.gate['table']
        self.arrays=np.load(a,allow_pickle=False)
        self.q,self.base,self.bin=(self.arrays[k] for k in ('q','base','bins'))
        assert self.bin.shape==self.base.shape==self.q.shape==(SIZE,)
        assert sum(r['size'] for r in self.gate['model']['bins'])==SIZE
        assert np.array_equal(np.bincount(self.bin),[r['size'] for r in self.gate['model']['bins']])
        for k,p in (('current',self.q),('fitted',self.base)):
            assert stamp(p)==self.gate['inventory'][k]['sha']
            assert np.isfinite(p).all() and p.min()>=.5/SIZE and abs(p.sum()-1.)<1.e-11
        self.frame=work/'slotFrame80.npy'

    def features(self):
        assert sha(self.frame)==self.meta['inputs']
        x=np.load(self.frame,mmap_mode='r',allow_pickle=False)
        assert x.shape==(SIZE,590) and x.dtype==np.float32 and np.isfinite(x).all()
        return x

    def sample(self,key):
        assert key in TAGS
        z={n:self.arrays[key+'_'+n] for n in COLUMNS}
        n=self.gate['data'][key]['n']
        assert n==len(z['slot'])==self.meta['sizes'][TAGS.index(key)]
        for k,a in z.items():
            assert np.isfinite(a).all() and a.shape==((n,2) if k=='values' else (n,))
        assert np.array_equal(np.unique(z['block']),np.arange(288))
        assert 0<=z['slot'].min()<=z['slot'].max()<SIZE
        assert z['steps'].min()>=1 and z['steps'].max()<=350
        return z
