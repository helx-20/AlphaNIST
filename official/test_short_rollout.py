"""Production, frozen and physical replay agree under resets, non-contiguous gathers and changing weights."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import torch
import short_rollout as live
from short_audit import verify
from piece_select import layout

def case(n,t,u,rank,trial):
    rng=np.random.default_rng([80,n,t,u,rank])
    def val(*shape):
        return torch.from_numpy(rng.normal(size=(32,n,*shape)).astype(np.float32))
    def refresh():
        st.step=0
    st=NS(clear=refresh,actions=val(8),rewards=val(1),dones=val(1)>0,actions_log_prob=val(1),
          observations={'policy':val(2),'critic':val(3)},values=val(1),returns=val(1),advantages=val(1))
    with torch.inference_mode():
        st.distribution_params=[val(8),val(8)]
    model=torch.nn.Linear(2,3)
    alg=NS(storage=st,actor=model,critic=model,pool_update=u-1)
    D=NS(root=torch.arange(n),ticks=0)
    draw=NS(loss=True,coverage=D)
    p=live.TrainingPool()
    p.round=u-1
    for j in range(4):
        draw.cursor=st.step=32
        D.ticks=((u-1)*4+j+1)*32
        idx=torch.arange((D.ticks-32)*n,D.ticks*n).reshape(32,n)
        D.roots=idx-(idx//n%13)*n
        D.slots=idx%131
        D.safe=val()>0
        st.actions=idx.float().unsqueeze(2).expand(-1,-1,8).clone()
        st.values=val(1)
        st.returns=(st.values+val(1)*(val(1)>0)) if trial==0 else st.values+val(1)
        draw.tasks=idx%5
        draw.failed=(idx%11==7)
        draw.weights=torch.from_numpy(rng.uniform(.001,2.78,(32,n)).astype(np.float32))
        if j<3:
            p.keep_and_clear(st,draw)
    obj=live.Intake.__new__(live.Intake)
    obj.alg=alg
    obj.draw=draw
    obj.pool=p
    obj.rank=rank
    obj.method='focus'
    obj.trial=NS(updates=2000)
    obj.history=[None]*(u-1)
    rand=torch.get_rng_state()
    with patch.object(live,'N',n),patch.object(live,'UNIT',t),patch.object(torch.cuda,'get_rng_state',torch.get_rng_state):
        obj.choose(D.ticks)
    assert torch.equal(rand,torch.get_rng_state()) and draw.cursor==st.step==32
    row=obj.history[-1]
    def raw(k):
        return p.bank[k].numpy().reshape(4,n,32).transpose(0,2,1).reshape(128,n)
    z=raw('weights')
    def check():
        return verify(row,z,'focus',rank,u,n,t)
    g,groups,fixed=check()
    ix=D.source_index.numpy()-128*n*(u-1)
    assert not g.ravel()[ix].any()
    np.testing.assert_array_equal(draw.weights.numpy(),fixed.ravel()[ix])
    for k,a in [('audit_roots',D.roots),('audit_slots',D.slots),('audit_safe',D.safe),('tasks',draw.tasks),('failed',draw.failed)]:
        np.testing.assert_array_equal(a.numpy(),raw(k).ravel()[ix])
    np.testing.assert_array_equal(st.actions[:,:,0].numpy(),D.source_index.numpy().astype(np.float32))
    np.testing.assert_array_equal(np.bincount((10*g+5*raw('failed')+raw('tasks')).ravel(),minlength=20),groups.ravel())
    b=p.bank
    y=torch.stack((b['weights'],(b['returns']-b['values']).squeeze(-1),b['failed'].float()),dim=2).numpy()
    flight,_=layout(y,1185000,rank)
    f=flight['S' if t==1 else 'E'][2]
    assert f['qmin']==row['qmin'] and f['qmax']==row['qmax']
    pi,ids,rows,w,offset=live.choose_rows(y[:,:,0],y[:,:,1],u,rank,t)
    assert np.max(abs(np.repeat(pi,t)*(.25/np.repeat(pi,t))-.25))<1.e-15
    assert f['expected_fail']==np.sum(pi*y[:,:,2].reshape(-1,t).sum(1))
    assert np.array_equal(w.reshape(n,32).T,draw.weights.numpy())
    if n<=8:
        for k,x in [('ids',row['ids'].roll(1)),('unit',32),('offset',1),('fixed','0'*64),('adv_hash','0'*64),
                    ('index_hash','0'*64),('square',1),('pi_hash','0'*64),('weight',row['weight']+1)]:
            old=row[k]
            row[k]=x
            try:
                check()
            except AssertionError:
                pass
            else:
                raise AssertionError(k)
            row[k]=old
        check()
    print('unit, lanes, update, rank, selected failures, maximum',t,n,u,rank,groups[0,1].sum(),row['maximum'])


if __name__=='__main__':
    torch.set_num_threads(2)
    for t in [8,1]:
        for rank in (0,1):
            for n,u in [(8,1),(7,91),(32,100),(16,2000)]:
                case(n,t,u,rank,0)
        case(4096,t,1,1,1)
