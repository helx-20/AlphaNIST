"""Verify all reported aggregates including the two rates with different denominators."""
from pathlib import Path
import os,sys
import numpy as np
from fresh_note import read,row,CODES


def test(home,k):
    data=[read(home,k,c) for c in CODES]
    for w in data:
        for choice in range(2):
            root=row(w,axis=choice)
            per=np.zeros(4)
            z=0
            for h in range(2):
                f=w['b'][choice,h]/w['b'][choice].sum()
                for j in range(5):
                    for g in range(6):
                        p=w['t'][j,g]
                        if p==0:
                            assert not w['a'][choice,h,j,g].any()
                            continue
                        x=row(w,axis=choice,half=h,task=j,band=g)
                        assert 0<=x['ratio']<=100.0000001
                        assert abs(x['ratio']*x['mass']-x['rate'])<1e-8
                        assert x['fresh']<=x['draws'] and x['ess']<=x['fresh']+1e-6
                        assert x['fail_ess']<=x['failed']+1e-6
                        per+=x['pieces']*f
                        z+=x['mass']*p*f
            np.testing.assert_allclose(per,root['pieces'],rtol=1e-10,atol=1e-10)
            assert abs(z-root['mass'])<1e-10
            assert abs(root['mass']-1)<.01
            assert abs(root['rate']-np.mean([row(w,axis=choice,task=j)['rate'] for j in range(5)]))<1e-8
    print(k,'two denominators and 360 layer cells checked')


if __name__=='__main__':
    home=Path(sys.argv[1]).resolve()
    os.chdir(home)
    for k in range(88,int(sys.argv[2])+1,4):
        test(home,k)
