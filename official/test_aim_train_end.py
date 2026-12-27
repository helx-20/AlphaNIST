"""Recover the exact feedback ledger on both segment lengths. Reject corrupt windows."""
import io
from contextlib import redirect_stdout
import torch
import numpy as np
from aim_live import ARMS,BASE,FIELDS,SCALE,BUNDLE,feedback
from aim_check import independent,ledger
from aim_train_end import INITIAL,FIELDS_U,inspect_rows,sessions
from aim_ledger_note import feedback as render
from aim_time import costs,RUNS,STEPS


def reject(tag,x):
    try:
        inspect_rows(tag,x)
    except AssertionError:
        return
    raise AssertionError('invalid ledger escaped')


def test():
    raw={}
    assert INITIAL==BASE and FIELDS==FIELDS_U and RUNS[3:]==tuple(ARMS)
    torch.set_num_threads(2)
    torch.manual_seed(3913)
    n=128
    for tag in ARMS:
        eps=torch.randn(n,8)
        y=torch.randn(n,8)
        z=torch.full_like(y,.3)
        x=torch.randn_like(y)
        s=torch.linspace(.1,1.2,8)
        b=torch.randn(n,8,dtype=torch.double)*.001
        b[9]=0
        v,mask,u,diag=feedback(tag,y,z,x,s,b)
        h=(v*eps.double()).sum(1)
        user=independent(tag,y,z,x,s,b)
        for a,d in zip(user,(u,v,diag),strict=True):
            torch.testing.assert_close(a,d,atol=1.e-10,rtol=1.e-10)
        org=torch.randn(n,dtype=torch.double)
        counts=[n,(h>0).sum(),(h<0).sum(),mask.sum(),v.square().sum(),h.sum(),h.square().sum(),
                (h*org).sum(),org.square().sum(),(org*(h+org)<0).sum()]
        sums=torch.cat((torch.as_tensor(counts,dtype=torch.double),diag.sum(0)))
        rows=sums.expand(36,-1).clone()*(32*4096/n)
        assert ledger(tag,rows)['n']==36*32*4096
        for length in (36,4000):
            values=sums.expand(length,-1).clone()*(32*4096/n)
            summary=ledger(tag,values)
            sample=dict(bundle=BUNDLE,tag=tag,base=BASE,active=True,fields=FIELDS,rows=values,sd=s)
            record=dict(bundle=BUNDLE,active=True,origin=BASE,sums=summary,sd=s.tolist())
            windows=sessions(sample,tag,record,length)
            assert len(windows)==(2 if length==36 else 40)
            assert windows[0]['first']==1 and windows[-1]['last']==length
            assert sum(w['sums']['n'] for w in windows)==summary['n']==32*4096*length
            for k in ('n','above_step','parallel2','axis_residual2','work','length','u_d','u2','limited'):
                z=values.numpy().copy()
                z[0,FIELDS.index(k)]=1e12
                reject(tag,z)
        raw[tag]=dict(ranks=[dict(windows=windows)]*2)
    s=io.StringIO()
    with redirect_stdout(s):
        render([(raw,{})]*2)
    t=s.getvalue()
    assert t.count('72,001')==t.count('80,000')==8
    v={tag:dict(training=[10.,11.],learn=3.,collect=8.,parent='p',model={'sha':'p'}) for tag in RUNS}
    result=costs([v,v])
    np.testing.assert_allclose(result[0,:4],np.array([22.,42.,16.,6.])/3600.)
    assert result[0,-1]==STEPS/11
    print('PASS active, projected, zero and target signals, corrupt sums and wall-clock rates')


if __name__=='__main__':
    test()
