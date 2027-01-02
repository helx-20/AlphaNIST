"""Test the correspondence of all displayed contrasts without evaluation logs."""
import io,contextlib
import numpy as np
from beta_cross import analyze,AGES,arms,CODES
from beta_note import show
from bridge_stats import diff


def test():
    rng=np.random.default_rng(318)
    base=rng.choice([0,1,2],size=(5,5,4096),p=[.997,.002,.001])
    slots=np.arange(base.size,dtype=np.int32).reshape(base.shape)%7506
    for aa,n in (((114,),44),(AGES,126)):
        u={}
        docs={}
        for age in aa:
            for v in arms(age):
                data={}
                for c in CODES:
                    p=.001*rng.random()+.001
                    y=rng.choice([0,1,2],size=base.shape,p=[1.-p,p-.0005,.0005])
                    u[age,v,c]=y
                    data[c]=dict(counts=np.bincount(y.ravel(),minlength=3).tolist())
                r=diff(u[age,v,'new'],u[age,v,'high'])
                docs[age,v]={'test':dict(groups=data,paired=dict(high_new=r,new_old=diff(base,u[age,v,'new']))),'reach':dict(test=dict(route_used=3))}
        t=analyze(slots,base,u,aa,100)
        t['draws']=5000
        f=io.StringIO()
        with contextlib.redirect_stdout(f):show(t,docs)
        assert f.getvalue().count('[')==n
        t['paired']['114_fnhd_fnhb_high']['net']+=1
        try:
            with contextlib.redirect_stdout(f):show(t,docs)
        except AssertionError:pass
        else:raise RuntimeError('missing net check')
    print('BETA_NOTE_OK')


if __name__=='__main__':test()
