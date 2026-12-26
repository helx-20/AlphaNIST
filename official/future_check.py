"""Check every score equation and frozen pairing against archived reference episodes."""
import numpy as np
from control_check import training as base_check,held,Replay,inspect
from control_fit import WIDTH
from future_fit import solve


def training(x,ref,pilot):
    fields=('episodes','normal','rhs','totals','gap','checks')
    assert set(x)==set(fields)|{'gram','cross','trace','trace_checks'}
    base_check({k:x[k] for k in fields},ref,pilot)
    m,u,q=[x[k].numpy() for k in ('gram','cross','trace')]
    assert m.shape==(WIDTH,WIDTH) and u.shape==(WIDTH,8) and q.shape==(17,)
    assert np.isfinite(m).all() and np.isfinite(u).all() and np.isfinite(q).all()
    assert q[0]>0. and (q[9:]>=0.).all()
    np.testing.assert_allclose(m[0,0],q[0],rtol=1.e-10)
    assert (abs(u[0]-q[1:9])<=1.e-10*np.maximum(1.,q[9:])).all()
    assert (abs(q[1:9])<=q[9:]+1.e-10*np.maximum(1.,q[9:])).all()
    np.testing.assert_allclose(m,m.T,rtol=1.e-10,atol=1.e-11*q[0])
    proof=x['trace_checks']
    if pilot:
        v=np.asarray(proof)
        assert v.shape==(1,2) and np.isfinite(v).all() and v.min()>=0. and v.max()<.001
        solve(m,u,q)
    else:
        assert not proof
    return x


def examine(r,z,j,head,pilot,u,mode,pin):
    assert mode in ('pilot','fit','formal') and (mode=='pilot')==pilot
    assert r['backward']=='highest' and z['control_pin']==pin
    assert ('equations' in z)==(mode!='formal') and ('comparison' in z)==(mode!='fit')
    q=inspect(r,z,j,8,head,pilot,Replay('new8',j.pool),limit=32)
    assert r['counts'][3]==int(q['use'][:,3].sum())
    record=dict(reference=r['refs'],births=r['births'],copies=r['counts'][3],all_pairs=r['union'])
    a=training(z['equations'],z['reference'],pilot) if mode!='formal' else None
    b=held(z,z['comparison'],q,u,pilot) if mode!='fit' else None
    if a is not None:
        record.update(gap=a['gap'],rows=int(a['totals'][0]),checks=a['checks'],trace_checks=a['trace_checks'])
    if b is not None:
        record.update(steps=float(b[26]),norm_checks=z['comparison']['checks'])
    return a,b,record,q['err'],q['pred_err']
