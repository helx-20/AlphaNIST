"""Validate branch identities and control products against archived unmodified gradients."""
import numpy as np
from capacity_check import Replay
from control_fit import WIDTH
from control_stats import COUNT
from stream_evidence import inspect


def projection(x,pilot):
    assert len(x)==(2 if pilot else 0)
    if pilot:
        a=np.array(x)
        assert a.shape==(2,2) and np.isfinite(a).all() and a.min()>=0. and a.max()<.001


def training(x,ref,pilot):
    assert set(x)=={'episodes','normal','rhs','totals','gap','checks'}
    projection(x['checks'],pilot)
    assert x['episodes']==len(ref['steps']) and 0<=x['gap']<.001
    m,u,q=[x[k].numpy() for k in ('normal','rhs','totals')]
    assert (m.shape,u.shape,q.shape)==((WIDTH,WIDTH),(WIDTH,),(8,))
    assert np.isfinite(m).all() and np.isfinite(u).all() and np.isfinite(q).all()
    length=ref['steps'].numpy().astype(np.float64)
    w=ref['weight'].numpy().astype(np.float64)
    assert length.sum()==q[0] and q[3]>0.
    np.testing.assert_allclose(length@w,q[1],rtol=1.e-12,atol=1.e-11)
    np.testing.assert_allclose([m[0,0],u[0]],q[3:5],rtol=1.e-10,atol=1.e-10*max(1.,q[7]))
    np.testing.assert_allclose(m,m.T,atol=1.e-11*q[3],rtol=1.e-11)
    return x


def shape(matrix,diag,values):
    n=len(values)
    assert matrix.shape==(n,2,3,3) and diag.shape==(n,2)
    assert np.isfinite(matrix).all() and np.isfinite(diag).all() and (diag>=0.).all()
    np.testing.assert_array_equal(matrix,matrix.swapaxes(-2,-1))
    np.testing.assert_allclose(matrix[:,:,0,0],values,rtol=1.e-10,atol=1.e-10)
    block=matrix[:,:,1:,1:]
    # The lower block uses the same control for both centers. It must be PSD.
    if n:
        eig=np.linalg.eigvalsh(block)
        assert (eig[:,:,0]>=-1.e-10*np.maximum(eig[:,:,1],1.)).all()


def held(z,x,q,u,pilot):
    assert set(x)=={'checks','reference','pairs','ref_diag','pair_diag'}
    if pilot:
        assert len(x['checks'])==1 and x['checks'][0][1]==0 and 0<=x['checks'][0][0]<.001
    else:
        assert not x['checks']
    ref=z['reference']
    v=ref['values'].numpy()
    du=u[ref['slot'].numpy()]
    assert (du>0.).all()
    a,b,c,d=[x[k].numpy() for k in ('reference','pairs','ref_diag','pair_diag')]
    shape(a,c,v)
    shape(b,d,z['gain'].numpy())
    f=q['use'][:,3]
    assert f.dtype==np.bool_ and len(f)==len(b)
    use=q['vec'][f]
    t=ref['steps'].numpy()
    uniform=np.r_[du@t,(v/du[:,None]).sum(0)]
    row=np.r_[q['base'],uniform,q['denominator'],a.sum(0).ravel(),use[:,0].sum(),
              b[f].sum(0).ravel(),c.sum(0),d[f].sum(0)]
    assert row.shape==(COUNT,) and np.isfinite(row).all()
    np.testing.assert_allclose(b[f,:,0,0].sum(0),use[:,1:].sum(0),rtol=1.e-10,atol=1.e-10)
    return row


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
        record.update(gap=a['gap'],rows=int(a['totals'][0]),checks=a['checks'])
    if b is not None:
        record.update(steps=float(b[26]),norm_checks=z['comparison']['checks'])
    return a,b,record,q['err'],q['pred_err']
