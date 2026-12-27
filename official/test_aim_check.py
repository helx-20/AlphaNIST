"""Check the independent replay on saved-format arrays and invalid ledgers."""
import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from aim_live import ARMS,BASE,FIELDS,SCALE,BUNDLE,feedback
from aim_check import advice,independent,ledger


def reject(tag,row):
    try:
        ledger(tag,row)
    except AssertionError:
        return
    raise AssertionError('invalid ledger escaped')


def test():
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
        for k in ('n','d2','residual2','axis_residual2','u2','work','above_step','defined','ah'):
            bad=rows.clone()
            bad[-1,FIELDS.index(k)]=1.e16
            reject(tag,bad)
        obj=dict(eps=eps,b=b,v=v,u=u,h=h,task=torch.zeros(n,dtype=torch.long),
             age=torch.zeros(n,dtype=torch.long),value=torch.zeros(n),x=x,mu=y,sd=z,policy=torch.zeros(n,150),
             hazard=torch.zeros(n,2),diag=diag)
        examples=[]
        contrast=[]
        for block in (0,1,15,35):
            before=org.float().repeat(32,1)
            after=before+h.float()[None,:]
            items=[dict(obj,tick=32*block+i) for i in range(32)]
            items[0]['perception']=torch.zeros(n,2304)
            examples.append(dict(index=block,items=items,before=before,after=after))
            contrast.append(dict(block=block,after=before[:,:,None]))
        log=dict(tag=tag,fields=FIELDS,rows=rows,active=True,scale=SCALE,bundle=BUNDLE,base=BASE,sd=s,examples=examples)
        q=dict(advice=log,ticks=36*32,samples=[dict(tick=0,eps=eps,mu=y,sd=z)],contrast=dict(examples=contrast))
        with patch.dict(sys.modules,{'renew_plan':SimpleNamespace(TAG=tag)}):
            assert advice(q)['checked']==128
            examples[1]['items'][0]['v']=v.flip(0)
            try:
                advice(q)
            except AssertionError:
                pass
            else:
                raise AssertionError('swapped lane')
    print('PASS explicit projectors, trajectory examples and 40 invalid ledgers or lane permutations')


if __name__=='__main__':
    test()
