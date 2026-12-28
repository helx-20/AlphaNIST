"""Verify reporting balances, decisions, and a damaged rate series on synthetic increments."""
import numpy as np
from balance_update_stats import measures,simultaneous
from balance_update_note import render
from contextlib import redirect_stdout
from io import StringIO


def test():
    x=np.random.default_rng(765).normal(size=(96,3,4,2,7))
    x[:,2]*=.4
    m=x.mean(3)
    p=m.mean(2)
    q=p@p.transpose(0,2,1)
    d,h,e=((x[:,:,:,0]-x[:,:,:,1])**2).sum(-1).mean(-1)/2, m.var(2).sum(2),(x*x).sum(-1).mean((2,3))
    r,t=measures(q,p@p.sum(0).T-q,d,h,e)
    obj=dict(codes='CRB',pieces=t,**simultaneous(r))
    assert obj['half']
    raw=dict(rows=[dict(rates=np.ones((3,20))*.0001) for _ in x])
    f=StringIO()
    with redirect_stdout(f):
        render(obj,raw,.00001)
    assert f.getvalue().count('B 对')==4 and '一半以上' in f.getvalue()
    for key in ['half','reduced','variance','rates']:
        if key in obj:obj[key]=False
        if key=='variance':obj['pieces']['group'][0]+=.01
        if key=='rates':raw['rows'][1]['rates'][1,1]=0
        try:
            with redirect_stdout(StringIO()):
                render(obj,raw,.00001)
        except AssertionError:pass
        else:raise AssertionError(key)
        if key in obj:obj[key]=True
        if key=='variance':obj['pieces']['group'][0]-=.01


if __name__=='__main__':
    test()
    print('parameter balances and replay reporting passed')
