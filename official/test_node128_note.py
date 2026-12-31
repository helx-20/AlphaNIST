"""Check printed four-point differences with task and bank axes in different orders."""
from contextlib import redirect_stdout
import numpy as np
from io import StringIO
from copy import deepcopy
import node128_note as note
import node128_panel as panel
from node128_stats import compare,ARMS,SEED
import torch


def capture(q,rows):
    links={m:(1,2,'a','b') for m in ARMS}
    with redirect_stdout(StringIO()) as stream:
        note.report(q,rows,links)
    return stream.getvalue()


def check():
    rng=np.random.default_rng(SEED)
    slots=np.tile(np.arange(4096).reshape(1,1,-1)//2,(5,5,1))
    x=np.zeros((4,4,5,5,4096),dtype=np.uint8)
    for a in range(4):
        for m in range(4):
            for b in range(5):
                for t in range(5):
                    n=(4-m)*18+2*a+b+3*t
                    i=rng.choice(4096,n,replace=False)
                    x[a,m,b,t,i]=1+np.arange(n)%5
    q=compare(x,slots,100)
    rows=[]
    for v in x:
        raw=panel.tables(v)
        rows.append([raw['counts'][m] for m in ARMS])
    rows=np.array(rows)
    np.testing.assert_array_equal(rows,np.stack([(x==i).sum((2,4)) for i in range(6)],axis=2))
    s=capture(q,rows)
    assert s.count('|')>50 and s.count('百分点')==1
    terms=[(x==0),(x>=1)&(x<=3)]
    for i,y in enumerate(terms):
        d=y.sum((2,3,4))
        difference=(d[:,3]-d[:,1]).mean()
        assert f'{difference:+.2f}' in s
        target=q['items']['late_'+('success','fewer_force')[i]+'_XA_A']['pp']
        np.testing.assert_allclose(target,difference*(-1)**i*100/102400,atol=1e-11)
    for k in q['items']:
        b=deepcopy(q)
        b['items'][k]['pp']+=0.01
        try:
            capture(b,rows)
        except AssertionError:
            continue
        raise AssertionError('misreported contrast '+k)
    assert capture(compare(0*x,slots,100),0*rows+np.array([20480,0,0,0,0,0])[None,None,:,None]).count('无法估计区间')==10
    print('Shuffled full panel, ten altered results and the zero-dispersion panel passed')


if __name__=='__main__':
    torch.set_num_threads(2)
    check()
