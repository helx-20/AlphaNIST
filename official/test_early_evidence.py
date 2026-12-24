"""Synthetic panels: cyclic ages, small pools, ties, selected weights, flags and bad receipts."""
import numpy as np
import torch
from early_choice import columns,select,AGES,RULES,PRICE,FLAGS
from cycle_rule import FULL,REF
from early_evidence import inspect,signature,CREDIT,binary


def make(i,count):
    torch.manual_seed(766500+i+count)
    t=AGES[i%4]
    order=torch.randperm(FULL)
    origin=torch.rand(FULL)*1.6+.1
    task=torch.randint(0,5,(FULL,))
    pred=torch.rand(FULL,2,dtype=torch.double)*200.+1.
    pred[:128,0]=1.e6
    prob=torch.randn(FULL,3).softmax(1)
    prob[:1000]=torch.tensor([1.,0.,0.])
    p=prob[:,1:].sum(1)
    active=torch.zeros(FULL,dtype=torch.bool)
    ref=order[:REF]
    active[ref]=torch.arange(REF)%2==1
    active[order[2*REF:2*REF+count]]=True
    grid=columns(origin,p,pred)
    panel=dict(order=order,origin=origin,task=task,pred=pred,p=p,prob=prob,active=active,grid=grid,
               x=torch.randn(FULL,294),v=torch.randn(FULL),slot=torch.randperm(FULL))
    sel=select(order,active,grid,pred[:,1])
    a,b=sel.source,sel.destination
    n=len(a)
    vals=torch.randn((n,4),dtype=torch.double)
    vals[:,2].abs_()
    if t==32:
        vals[:,2:]=0
    vals[:,0]=vals[:,1:].sum(1)
    steps=torch.randint(1,351-t,(n,2))
    flags=torch.zeros((n,2,5),dtype=torch.bool)
    flags[:,:,3]=True
    flags[::3,0,0]=True
    flags[1::3,1,3]=False
    flags[1::3,1,4]=True
    end=torch.zeros((REF,5),dtype=torch.bool)
    end[:,3]=True
    end[::2,0]=True
    lens=torch.where(active[ref],t+20,t)
    x=torch.column_stack((a,b,task[a],origin[a],steps,vals[:,0],pred[a,1])).tolist()
    ref_info=dict(count=REF,length=int(lens.sum()),variance=2.,weight=float(origin[ref].double().sum()))
    r=dict(index=i,at=t,price=PRICE,rules=RULES,order=signature(order),assignment=signature(order,origin,task),
           eligible=count,forks=x,members=sel.use.int().tolist(),proof=[],reference=ref_info,
           credit=dict(raw=dict(columns=CREDIT,values=vals.tolist()),
                       adam=dict(columns=CREDIT,values=(vals*2).tolist(),reference=4.)))
    f=dict(age=t,flags=FLAGS,panel=panel,src=a,dst=b,x=panel['x'][a],key=panel['slot'][a],
           p=p[a],val=panel['v'][a],steps=steps,terminal=flags,actions=torch.randn(n,2,8),
           adv=torch.randn(n,2),gae_gap=0.,dist=[torch.zeros((n,2,8)),torch.ones(n,2,8)],
           ref_terminal=end,ref_time=lens)
    return r,f


def reject(r,f):
    try:
        inspect(r,f,False)
    except AssertionError:
        return
    raise AssertionError('fault not detected')


def run():
    for i,count in enumerate([0,1,23,24,3800,2048,30,31]):
        r,f=make(i,count)
        info=inspect(r,f,False)
        assert info['use'].shape[1]==5 and info['use'][:,1].sum()==min(count,24)
        np.testing.assert_array_equal(info['y'][::3,0],1)
        np.testing.assert_array_equal(info['y'][1::3,1],2)
        np.testing.assert_allclose(info['g'][:,0]*2,info['g'][:,1])
        reject(dict(r,order='bad'),f)
        reject(dict(r,at=AGES[(i+1)%4]),f)
        reject(r,dict(f,ref_time=f['ref_time']+1))
        reject(r,dict(f,gae_gap=1.e-5))
        if count:
            reject(r,dict(f,terminal=torch.zeros_like(f['terminal'])))
            reject(r,dict(f,key=f['key']+1))
            bad=f['panel']['grid'].clone()
            bad[0,0]+=.1
            reject(r,dict(f,panel=dict(f['panel'],grid=bad)))
            r['credit']['raw']['values'][0][2]+=1.
            reject(r,f)
    p=np.linspace(0,1,13)
    for x in (0.,1.):
        for y in (0.,1.):
            b=binary(p+.1,np.tile([x,y],(len(p),1)),p)
            np.testing.assert_allclose(b[:,0],(p+.1)**2*(x-y)**2/4)
            np.testing.assert_allclose(b[:,0]+b[:,1],b[:,2],atol=1.e-13)
    print('All ages, first-terminal flags, shuffled ranks and membership, zero sources, gradient ledger and binary identities OK')


if __name__=='__main__':
    torch.set_num_threads(2)
    run()
