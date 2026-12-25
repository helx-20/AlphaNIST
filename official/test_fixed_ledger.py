"""The evaluation-only copy score must not be billed, even when every slot could be used."""
import numpy as np
from copy import deepcopy

from fixed_ledger import prices,close,AGES
from renew_binary import moments,finish,total
from renew_traffic import W


def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError('bad fixed-table counts accepted')


def outcomes(n,dup,f):
    z=np.ones(n)
    return moments(w=z,split=np.full(n,dup,bool),label=np.full(n,f),
                   single=32*z,extra=z*8*dup,actual=8*z*dup)


def test():
    n=36
    q=2*(4*n-1)
    for shadow in (True,False):
        b=np.array([[50,90,39,0 if shadow else 39],[16,9,9,0 if shadow else 4],
                    [30,40,18,0 if shadow else 18],[20,1,17,0]])
        d=prices(b,shadow)
        assert d['possible']==61 and d['actual']==(0 if shadow else 61) and d['shadow']==(61 if shadow else 0)
        assert d['limited_by_space']==42 and d['vetoes']==3
        full=prices(np.tile([120,110,40,0 if shadow else 40],(143,1)),shadow)
        assert full['possible_empty']==0 and full['possible_full']==143
        assert full['actual_empty']==(143 if shadow else 0)
        assert full['actual_full']==(0 if shadow else 143)
        reject(prices,b,not shadow)
        m=np.tile(b[1],(q,1))
        o=prices(m,shadow)
        k=o['actual']
        extra=int(k>0)
        used=16000
        body=dict(raw=28+2*extra,roots=28+extra,extra=extra,safety=5,selected=k,replaced=k,
                  acted=used,total_steps=2*W*32*n,steps=k*8,cross_steps=k*3)
        ages=[total([outcomes(9900,False,0.),outcomes(10,False,1.)]),
              outcomes(40*extra,True,0.),outcomes(10*extra,True,.5),
              outcomes(extra,True,1.),outcomes(extra,True,0.)]
        assert len(ages)==len(AGES)
        a=dict(total=body,mature=finish(total(ages)),opportunities=o,
               ages=ages,periods=[total(ages)],tasks=deepcopy(ages),draws=used+k+8,post_final=8)
        close(a,shadow,n)
        reject(close,a,not shadow,n)
        for field in ('acted','total_steps','replaced','extra','selected'):
            z=deepcopy(a)
            z['total'][field]+=1
            reject(close,z,shadow,n)
        for field in ('nominal','possible','shadow','actual'):
            z=deepcopy(a)
            z['opportunities'][field]+=1
            reject(close,z,shadow,n)
        for field in ('ages','periods','tasks'):
            z=deepcopy(a)
            z[field][0]['mass']+=.01
            reject(close,z,shadow,n)


if __name__=='__main__':
    test()
    print('fixed-table control, repeated shadow opportunities and complete weighted outcomes OK')
