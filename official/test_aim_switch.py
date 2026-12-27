"""Cross-check all six pair margins, raw three-way cells, and layout."""
import contextlib,io
from copy import deepcopy
import numpy as np
from aim_switch import cells,verify,report,AGES,METHODS
from aim_note import frame,line


def test():
    r=np.random.default_rng(93376)
    raw={}
    totals=[]
    pairs={}
    expect={}
    for age in AGES:
        y=r.random((7,102400))<.082
        p,j,l=y[[0,4,6]]
        expect[str(age)]=np.histogramdd(np.column_stack((p,j,l)).astype(float),bins=[[-.5,.5,1.5]]*3)[0].astype(int).tolist()
        totals.append(y.sum(1))
        pairs[str(age)]={}
        for i,m in enumerate(METHODS):
            raw[m,age]=dict(clean=y[i].reshape(5,5,4096))
            for h,k in enumerate(METHODS[:i]):
                z=y[i].astype(int)-y[h].astype(int)
                pairs[str(age)][m+'_'+k]=dict(clean=dict(increases=int((z==1).sum()),decreases=int((z==-1).sum())))
    totals=np.array(totals).T
    x=cells(raw)
    assert x==expect
    out=io.StringIO()
    with contextlib.redirect_stdout(out):
        report(x,pairs,totals,frame,line)
    assert '共同挽回' in out.getvalue()
    for a in AGES:
        for j in range(2):
            for k in range(2):
                b=deepcopy(x)
                b[str(a)][j][k][0]-=1
                b[str(a)][j][k][1]+=1
                try:
                    verify(b,pairs,totals)
                except AssertionError:
                    continue
                raise ValueError(a)
    print('PASS P/J/L raw intersections and 32 altered margins')


if __name__=='__main__':
    test()
