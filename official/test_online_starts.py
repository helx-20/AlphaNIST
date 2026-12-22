"""Run the adaptive proposal through two changes on CPU and replay every reset."""
from types import SimpleNamespace
import copy
import torch
import numpy as np

from online_starts import OnlineStarts,propose,SPAN,CAP
from online_report import verify,measures
from target_reset import TestStarts,probabilities
from tree_slots import SlotAudit
from risk_coverage import FIELDS


def reject(fn):
    try:
        fn()
    except (AssertionError,RuntimeError):
        return
    raise AssertionError('corrupt history was accepted')


def edge():
    cells=torch.arange(43)
    stream=OnlineStarts(cells,12345)
    gen=torch.Generator().manual_seed(12345)
    u=torch.cat([torch.rand(65536,generator=gen,dtype=torch.float64) for _ in range(2)])
    base=torch.arange(len(cells),dtype=torch.float64)+1
    off=0
    for first,score,count in ((0,None,4096),(1950,base**5,61439),(3550,1/base,4096)):
        _,q=probabilities(cells,score)
        if first:
            stream.ticks=first-1
            stream._set_law(first,q)
        if first==3550:
            assert len(stream.buffer)==1
        actual=stream.draw(count)
        order=(cells%5).argsort(stable=True)
        expected=order[torch.searchsorted(q[order].cumsum(0),u[off:off+count],right=True)]
        assert torch.equal(actual,expected)
        off+=count


@torch.inference_mode()
def test():
    edge()
    n=64
    ticks=4096
    seed=66
    cells=torch.arange(13,dtype=torch.int32)
    zero=torch.zeros(len(cells),3,dtype=torch.double)
    torch.testing.assert_close(propose(cells,zero),TestStarts(cells,0).p)
    lanes=torch.arange(n)
    acc=SimpleNamespace(sampled_slots=torch.full((n,),-1,dtype=torch.int32))
    def reset(*,env_ids,state_ids):
        acc.sampled_slots[env_ids]=state_ids[env_ids]
        return acc.sampled_slots
    acc._sampler=SimpleNamespace(reset=reset)
    sam=OnlineStarts(cells,seed+760000)
    sam.attach(acc)
    base=TestStarts(cells,seed+760000)
    audit=SlotAudit(cells,['a','b','c'])
    initial=acc._sampler.reset(env_ids=lanes).clone()
    assert torch.equal(initial,base.draw(n))
    age=torch.zeros(n,dtype=torch.long)
    horizon=9+(lanes*43)%342
    horizon[::8]=350
    count=torch.zeros_like(age)
    rows=[]
    blocks=[]
    snapshots={}
    for t in range(1,ticks+1):
        ticket=sam.tickets.clone()
        slot=acc.sampled_slots.long().clone()
        weight=acc.episode_ratio.clone()
        start=t-1-age
        if t==SPAN+CAP+1:
            reject(lambda:sam.observe(t,slot,age,weight+0.001,age<0,age<0,age<0,ticket))
        if t%32==1:
            blocks.append([])
        blocks[-1].append(weight.double().sum().item())
        done=age+1==horizon
        unsafe=done&((slot==0)|(((count+lanes)%5==0)&(slot!=2)))
        failed=unsafe|(done&(horizon==350))
        audit.add(slot,cells[slot].long()%5,torch.ones_like(weight),age,done,failed,unsafe,unsafe)
        if failed.any():
            j=lanes[failed]
            rows.append(torch.stack(((t-1)*n+j,start[failed]*n+j,slot[failed],
                                     unsafe[failed],weight[failed].double()),1))
        ids=lanes[done]
        if len(ids):
            acc._sampler.reset(env_ids=ids)
            if t<SPAN+CAP:
                assert torch.equal(acc.sampled_slots[ids],base.draw(len(ids)))
        sam.observe(t,slot,age,weight,done,failed,unsafe,ticket)
        count+=done
        horizon[done]=9+(count[done]*13+ids*43)%342
        horizon[::8]=350
        age=torch.where(done,0,age+1)
        for b in (SPAN+CAP,2*SPAN+CAP):
            if b<=t<b+100:
                s=acc.sampled_slots.long()
                old=(t-age)<b
                new=~old
                continuous=(s[:,None]==s[None,:])&old[:,None]&new[None,:]
                i,j=torch.where(continuous)
                if len(i) and (acc.episode_ratio[i]!=acc.episode_ratio[j]).any():
                    assert torch.equal(acc.episode_ratio[i],sam.previous[s[i]])
                    assert torch.equal(acc.episode_ratio[j],sam.ratio[s[j]])
                    snapshots[b]=True
    assert len(snapshots)==2
    totals=torch.tensor(blocks,dtype=torch.float64).sum(1)
    table=torch.cat(rows)
    norm=table[:,4]*n*32/totals[table[:,0].long()//(32*n)]
    coverage=dict(loss=True,n=n,ticks=ticks,fields=list(FIELDS),
                  rows=torch.cat((table,norm[:,None],norm.round()[:,None]),1),
                  step_draws=torch.tensor([[0,32*n,0]]*(ticks//32)))
    result=dict(seed=seed,ticks=ticks,first=initial,slots=audit.data(),draws=sam.counts,
                draw_summary=sam.audit(),p=sam.p,q=sam.q)
    win,billed=verify(0,result,coverage,n)
    assert len(win)==3 and np.array_equal(billed,coverage['rows'].numpy())
    assert sum(d['failed'] for d in win)==len(billed)
    other=verify(1,result,coverage,n)[1]
    parts=measures(np.concatenate((billed,other)),ticks,n)
    assert parts['any']['reset']['events']==2*len(billed)
    assert parts['safety']['loss']==parts['later_safety']['loss']
    assert parts['any']['reset']['root_ess']<2*len(billed)
    assert win[0]['min_ratio']==1 and win[1]['min_ratio']<1<win[1]['max_ratio']<2
    for key in ('laws','rows','limits','uniforms','cdf'):
        x=copy.deepcopy(result)
        a=x['draw_summary'][key]
        if key=='laws':
            a[1,0]*=1.1
        elif key=='rows':
            a[1,5]+=1
        elif key=='cdf':
            a[1,0]*=.9
        elif key=='limits':
            a[1]+=1
        else:
            a[-1]=1.
        reject(lambda:verify(0,x,coverage,n))
    # Two requests at the same tick, swapped tickets preserve every per-slot total.
    altered=copy.deepcopy(result)
    a=altered['draw_summary']['rows']
    idx=torch.where(a[:,6]<n)[0]
    i,j=idx[0],idx[torch.where(a[idx,2]!=a[idx[0],2])[0][0]]
    a[[i,j],6]=a[[j,i],6]
    reject(lambda:verify(0,altered,coverage,n))
    # These starts consumed the same 65,536-uniform buffer despite two proposal changes.
    assert 0<sam.total<65536 and len(sam.buffer)==65536-sam.total
    broken=copy.deepcopy(coverage)
    broken['rows'][0,5]*=.99
    reject(lambda:verify(0,result,broken,n))
    assert sam.draw(0).numel()==0
    reject(sam.audit)
    print('ONLINE_RESET_OK',len(billed),[w['starts'] for w in win])
    return result,coverage


if __name__=='__main__':
    test()
