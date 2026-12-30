"""Independent walk of unequal row splits and corruption checks on the stored pilot."""
from pathlib import Path
import torch
import numpy as np
import sys
from repeat_path import read_pair,LANES


def verify(a,b):
    z=read_pair(a,b)
    dx=np.zeros(LANES)
    df=dx.copy()
    x=y=h=0
    for i,(m,n) in enumerate(zip(map(int,a['length']),map(int,b['length']),strict=True)):
        count=min(m,n)
        for k in ['eps','aux','path']:
            v=a[k][x:x+count].numpy()
            w=b[k][y:y+count].numpy()
            if k=='eps':
                assert (v==w).all()
            if k=='aux':
                s=np.where((v[:,7:]!=w[:,7:]).any(1))[0]
                end=s[0] if len(s) else count
                assert z['command'][i]==(end+1 if end<count else 0) and end>0
                aux=(v[:,:7]!=w[:,:7]).any(1)
            if k=='path':
                changes=np.flatnonzero(aux|(v!=w).any(1))
                assert z['sensor'][i]==(changes[0]+1 if len(changes) else 0)
                q=v[:end].astype(float)-w[:end]
                df[i]=np.abs(q[:,7]).max()
                dx[i]=np.sqrt((q[:,:3]**2).sum(1)).max()*1000
        x+=m
        y+=n
        h+=count
    np.testing.assert_array_equal(df,z['df'])
    np.testing.assert_allclose(dx,z['dx'],rtol=1.e-11,atol=1.e-12)
    for k in ['eps','slots','raw','q','friction']:
        fake=b.copy()
        fake[k]=fake[k].clone()
        fake[k].view(-1)[0]+=1
        try:
            read_pair(a,fake)
        except AssertionError:
            continue
        raise AssertionError(k)
    return h


if __name__=='__main__':
    raw=torch.load(Path(sys.argv[1])/'case120ease'/'pilota.pt',map_location='cpu',weights_only=True)
    used=0
    for j in [0,3]:
        r={x['m']:x for x in raw['rows'][j:j+3]}
        assert raw['rows'][j+1]['m']==(2 if j==0 else 4)
        used+=verify(r[0],r[4])
    print(used,'common frames, 10 rejected perturbations')
