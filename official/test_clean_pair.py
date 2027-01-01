"""Synthetic one-bank changes embedded in five paired banks, with two hits on one slot."""
from itertools import product
import numpy as np
from clean_pair import classes,compare,SEEDS,TASKS


def case():
    base=[]
    alt=[]
    targets=[]
    for j,s in enumerate(SEEDS[1:]):
        n=20480
        spec=dict(seed=s,redrawn=0,inputs=['same']*8,device='gpu',node='one')
        ids=np.arange(8*2560).reshape(8,-1)%2560
        def rows():
            z=np.zeros((n,5),dtype=bool)
            z[:,3]=True
            return z
        left,right=rows(),rows()
        t=np.full(n,32,dtype=int)
        if j==1:
            left[[0,2560],1]=True
            left[0,2]=True
            right[512,2]=True
            right[2048]=[0,0,0,0,1]
            t[0]=8
        base.append((spec,ids,left))
        alt.append(({**spec,'node':'two'},ids,right))
        targets.append([dict(trials=[dict(length=row.tolist()) for row in t.reshape(8,-1)])]*2)
    out=compare(base,alt,targets)
    assert out['comparable'] and all(out['changed_device'])
    r=out['all']
    assert r['saved']==r['lost']==2 and r['n']==102400 and r['old']==r['new']==102398
    assert r['change']==[0,-2,1,1] and r['force']==[[1,1,0],[0,0,0]]
    assert abs(r['cluster_se_pp']-100*np.sqrt(6)/102400)<1.e-11
    assert out['tasks'][TASKS[0]]['saved']==2 and out['tasks'][TASKS[4]]['lost']==1
    alt[0][0]['inputs']=['diff']+['same']*7
    assert not compare(base,alt,targets)['comparable']
    alt[1]=(alt[1][0],alt[1][1].copy(),alt[1][2])
    alt[1][1][0,8]=200
    try:compare(base,alt,targets)
    except AssertionError:pass
    else:raise ValueError('slot swap accepted')
    for flags in list(product((False,True),repeat=5))[1:]:
        b,f,o,s,t=flags
        expected=1 if f else (2 if b or o else (0 if s else 3))
        assert classes(np.array([flags]))[0]==expected
    print('CLEAN_PAIR_OK')


if __name__=='__main__':case()
