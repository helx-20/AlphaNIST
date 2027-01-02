"""Extract the companion counter, linking each record to the original pool audit."""
from pathlib import Path
import json,sys,hashlib
import numpy as np

ORDER=tuple(i+b for b in 'zdo' for i in 'pun')
PROBE='71ed7590d39d66e33c64bb4f0eefa1992a1dfe04a8ba070fd9f701d254e00061'


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def read(home,f,h):
    assert digest(f)==h
    d=json.loads(f.read_text())
    n=d['n']
    assert d['tag']==('NormRoundPilotBasea' if n==1 else 'NormRoundFormalBasea')
    assert n in (1,48) and len(d['files'])==3*n and tuple(d['methods'])==ORDER
    root=home/'training/target20/search'/d['tag']
    run=home/'work/NIST-official'/('run'+d['tag']+'.sh')
    assert digest(run)==d['launch'] and PROBE in run.read_text()
    parts=np.empty((n,2,2,3,20,12))
    error=np.empty((n,2,2,3,5))
    for i in range(n):
        for r in range(2):
            src=root/f'window-{i}-{r}.json'
            assert d['files'][src.name]==digest(src)
            row=json.loads(src.read_text())['windows']
            assert len(row)==1
            samples=row[0]['samples']
            if n==1:
                # Pilot replays repetition 0 once to check reproducibility.
                assert len(samples)==3 and samples[0]==samples[2]
            else:
                assert len(samples)==2
            for j,g in enumerate(samples[:2]):
                assert g['repetition']==j and set(g['methods'])==set(ORDER)
                assert {k for k,m in g['methods'].items() if 'slope' in m}=={'nz','nd','no'}
                for k,met in enumerate(('nz','nd','no')):
                    inp=g['methods'][met]
                    assert inp['gauge']==d['gauge'][i][j][ORDER.index(met)]
                    x=np.array(inp['slope']['table'])
                    e=np.array(inp['slope']['err'])
                    assert x.shape==(20,12) and e.shape==(5,)
                    parts[i,r,j,k]=x
                    error[i,r,j,k]=e
    x=parts
    assert np.isfinite(x).all() and np.isfinite(error).all()
    assert np.min(error)>=0 and error[...,0].max()<1e-4 and error[...,1].max()<.002 and error[...,2:].max()==0
    assert (x[...,7:]>=0).all() and (x[...,7:9].sum(-1)<=1.).all()
    assert np.allclose(x[...,3:6].sum(-1),x[...,6],rtol=1.e-10,atol=1.e-10)
    assert np.allclose(x[...,0],x[:,:,0,0,0,0,None,None,None],rtol=0,atol=1.e-15)
    assert np.allclose(x[:,:,:,:,0],x[:,:,0,0,0,None,None,:],rtol=0,atol=1.e-15)
    return dict(source=h,collector=PROBE,tag=d['tag'],n=n,
                max_error=error.reshape(-1,5).max(0).tolist(),by_pool=x.mean(axis=(1,2)).tolist())


if __name__=='__main__':
    data=read(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
    with open(sys.argv[4],'x') as f:json.dump(data,f,allow_nan=False,separators=(',',':'),sort_keys=True)
    print(data['tag'],data['max_error'])
