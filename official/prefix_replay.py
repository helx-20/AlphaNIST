"""Compute refined variance caps directly from already archived count histograms."""
from pathlib import Path
import sys,hashlib,json
import torch
import numpy as np
from prefix_order import bank,bounds
from global_quota import CYCLE

SOURCES={'Rows':'01e9b5d5a420802326a545074adb4e996083c8c03daa6c60d9581013ca7e81fc',
         'Both':'86bc40205b36e1980e928939481e0a21773b90ce3a415cd79191c96cabece4b2'}


def table():
    x=torch.arange(20)
    b=.1*.9**(19.-x.double())
    m=bank(torch.device('cpu'))[1]
    d={}
    for c in range(1,21):
        prev=((torch.tensor(CYCLE)-x[:,None])%20<c).double()
        pair=[]
        for p in (prev,m[c-1]):
            assert p.shape==(20,20) and (p.sum(0)==c).all() and (p.sum(1)==c).all()
            score=(20/c*(p@b)-b.sum()).square().mean()
            pair.append(float(score))
        assert pair[1]<=pair[0]+1.e-15
        d[c]=pair
    return d


def read(root):
    out={}
    for method,sha in SOURCES.items():
        path=root/f'cleanGlobal{method}130.json'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
        raw=json.loads(path.read_bytes())
        assert raw['tag']==f'Clean{method}gGrowplainS80U8'
        assert [(r['update'],r['seed']) for r in raw['rows']]==[(i,k) for i in (1,8) for k in (80,81)]
        for div,key in [(4,'four'),(8,'eight')]:
            piece=[]
            for rec in raw['rows']:
                s=rec[key]
                cnt=torch.tensor(s['used'])
                energy=torch.tensor(s['energy'],dtype=torch.float64)
                assert cnt.shape==energy.shape==(20,) and cnt.sum()==131072
                assert (cnt*torch.arange(1,21)).sum()==131072*20//div
                val=bounds(cnt,energy).numpy()/(131072**2)
                assert np.isfinite(val).all()
                np.testing.assert_allclose(val[0],s['upper'],rtol=1.e-9,atol=1.e-16)
                assert (val[1]<=val[0]+1.e-14).all()
                piece.append(val)
            avg=np.mean(piece,axis=0)/(div//2)
            out[method+str(div)]=dict(standard=avg[0].tolist(),balanced=avg[1].tolist(),
                reductions=(1.-avg[1,[1,2,4]]/avg[0,[1,2,4]]).tolist())
    return dict(sources=SOURCES,blocks=table(),cases=out)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(read(Path(sys.argv[1])),indent=2,allow_nan=False))
