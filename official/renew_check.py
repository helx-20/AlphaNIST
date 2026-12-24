"""Independent chronological checks on fresh destinations, uncopied rewards and rank decisions."""
from pathlib import Path
import json
import os
import numpy as np
import torch

from renew_plan import RULE,TAG,LIMIT
from renew_rank import CENTER,FIT,score
from fork_head import load_frozen
from state_risk import digest,load
from pool_catalog import WIDTH


def align(data):
    n=data['updates']
    path=Path(f'SearchGrowplainS74U{n}.json')
    base=json.loads(path.read_bytes())
    assert base['log']==digest(path.with_suffix('.log'))
    for k in ('start','initial_lr','first','initial','sim','parent','age','entropy_on','entropy_off','bank','ticks'):
        assert base[k]==data[k],k
    assert data['rule']==RULE and data['center']==CENTER and data['fit']==FIT
    assert data['entropy_off']==0 and data['entropy_on']==n
    for key in ('table','ratio','risk','sha'):
        assert base['reference'][key]==data['reference'][key]
    result=[]
    for a,b in zip(data['actions'],base['actions'],strict=True):
        assert len(a['actions'])==len(b['actions'])==32
        for field in ('seed','before','after','update'):
            assert a[field]==b[field],field
        assert a['actions'][0]==b['actions'][0]
        result.append(sum(x==y for x,y in zip(a['actions'],b['actions'],strict=True)))
    return dict(control=digest(path),action_states_per_rank=32,equal_action_batches=result)


def lengths(at,ticks,t,lane):
    """First reset strictly after a copy. A reset at the last tick is a known termination."""
    stride=ticks+2
    events=np.sort(at%WIDTH*stride+at//WIDTH)
    i=np.searchsorted(events,lane*stride+t,side='right')
    u=np.r_[events,(WIDTH+1)*stride][i]
    known=u//stride==lane
    dur=np.where(known,u%stride,ticks)-t
    assert (dur>=1).all() and (dur<=350).all()
    return dur,known


def describe(at,ticks,t,lane):
    u,complete=lengths(at,ticks,t,lane)
    local=32-t%32
    return dict(steps=int(u.sum()),mean=float(u.mean()),censored=int((~complete).sum()),
                complete_mean=float(u[complete].mean()) if complete.any() else None,
                same_block=int(np.minimum(u,local).sum()),past_block=int((u>local).sum()),
                steps_past_block=int(np.maximum(u-local,0).sum()))


def panels(tape,steps):
    params=load_frozen(os.environ['FORK_FILE'],FIT,'cpu')
    file=Path(os.environ['CYCLE_FILE'])
    assert digest(file)==CENTER==params['pin']
    tables=load(file)['tables']
    sample=tape['panels']
    ids={t for t in [8,32,504,512,520,64000,64008,64360,*range(3200,steps,3200)] if t<steps}
    assert set(sample)==ids
    for t,v in sample.items():
        assert v['x'].shape==(4096,294)
        assert torch.isfinite(v['x']).all() and torch.isfinite(v['value']).all()
        assert torch.isfinite(v['p']).all() and ((v['p']>=0)&(v['p']<=1)).all()
        # Exact replay uses the same CUDA cards and TF32 mode. CPU recomputes
        # discrete lookups from recorded probabilities and verifies all ranks.
        z=tape['scores'][t//8-1]
        p=v['p']
        if RULE=='duration':
            from renew_rank import duration
            expected=duration(tables,v['value'],p,v['age'])
            assert torch.equal(expected,v['pred'][:,1])
            torch.testing.assert_close(v['pred'][:,0],p*(1.-p),atol=1.e-14,rtol=1.e-14)
        else:
            assert torch.isfinite(v['pred']).all() and (v['pred']>0).all()
        torch.testing.assert_close(z,merit(v['pred'].numpy(),v['weight'].numpy()),atol=1.e-11,rtol=1.e-12)
    return dict(checked=sorted(ids),basis='recorded_probability_and_prediction')


def merit(pred,w):
    return torch.from_numpy(pred[:,0]*w.astype(np.float64)**2/np.maximum(8.,pred[:,1]))


class Fresh:
    def __init__(self,tape,forks,steps,at,cut):
        self.moves=tape['moves'].numpy().astype(np.int64)
        self.choices=tape['selected'].numpy()
        self.budget=tape['budget'].numpy()
        self.scores=tape['scores'].numpy()
        self.tape=tape
        self.rows=forks['rows'].numpy()
        self.eligible=forks['per_check'].numpy()
        self.at=at
        self.steps=steps
        self.tail=len(at)-cut[steps]
        self.check=panels(tape,steps)
        self.i=self.j=self.cross=0
        self.task=np.zeros(5,dtype=np.int64)
        assert self.moves.shape==(tape['skipped'],11)
        assert self.choices.shape==(len(self.moves),4) and np.isfinite(self.choices).all()
        assert self.rows.shape==(len(self.moves),8)
        assert self.scores.shape==(steps//8-1,WIDTH) and np.isfinite(self.scores).all()
        assert self.scores.min()>=0 and self.eligible.shape==(len(self.scores),5)
        assert tape['acted']+len(self.moves)+self.tail==len(at) and tape['unacted']==self.tail
        np.testing.assert_array_equal(np.c_[self.moves[:,0],self.moves[:,5],self.moves[:,7]],self.rows[:,[0,3,2]])
        assert (self.rows[:,[4,5,7]]==[2,12,1]).all()
        assert np.bincount(self.rows[:,1].astype(int),minlength=5).tolist()==forks['counts'][:,1].tolist()
        assert (forks['counts'][:,2:4]==0).all()
        assert (self.eligible.sum(0)==forks['counts'][:,0].numpy()).all()
        assert (self.choices[:,0]>=0).all() and (self.choices[:,0]<=1).all()
        assert (self.choices[:,2]>=1.-1.e-10).all() and (self.choices[:,2]<=350.+1.e-10).all()
        if RULE=='duration':
            p=self.choices[:,0]
            np.testing.assert_allclose(self.choices[:,1],p*(1.-p),atol=1.e-14,rtol=1.e-14)
        assert len(np.unique(self.moves[:,4]))==len(self.moves)
        self.weight=self.moves[:,8].astype(np.int32).view(np.float32)
        exp=merit(self.choices[:,1:3],self.weight).numpy()
        actual=self.scores[self.moves[:,0]//8-1,self.moves[:,1]]
        np.testing.assert_allclose(actual,exp,atol=1.e-12,rtol=1.e-12)
        np.testing.assert_array_equal(actual.astype(np.float32),self.rows[:,6])
        assert (self.moves[:,0]>0).all() and (self.moves[:,0]%8==0).all()
        self.occupancy=None

    def apply(self,t,age,units,slot,root,tasks,weight):
        i=self.i
        assert t==(i+1)*8
        active=np.flatnonzero((age>=32)&(age<=128)&(units==12))
        fresh=np.flatnonzero(age==0)
        assert (units[fresh]==12).all()
        wish=min(LIMIT,len(active))
        k=min(wish,len(fresh)//2)
        assert self.budget[i].tolist()==[len(active),len(fresh),wish,k]
        assert np.array_equal(np.bincount(tasks[slot[active]],minlength=5),self.eligible[i])
        if t in self.tape['panels']:
            data=self.tape['panels'][t]
            assert np.array_equal(age,data['age'].numpy())
            assert np.array_equal(weight,data['weight'].numpy())
        self.i+=1
        if not k:
            return
        s=slice(self.j,self.j+k)
        self.j+=k
        time,src,dst,order,roots,slots,skipped,a,*_=self.moves[s].T
        assert (time==t).all() and 0<=order.min() and order.max()<len(fresh)
        assert len(np.unique(order))==k and np.array_equal(fresh[order],dst)
        ranked=active[np.argsort(-self.scores[i,active],kind='stable')[:k]]
        assert np.array_equal(src,ranked)
        assert np.array_equal(roots,root[src]) and np.array_equal(a,age[src])
        assert np.array_equal(slots,slot[src]) and np.array_equal(skipped,slot[dst])
        assert np.array_equal(self.weight[s],weight[src])
        assert np.array_equal(self.rows[s,1],tasks[slots])
        self.cross+=int((tasks[slots]!=tasks[skipped]).sum())
        self.task+=np.bincount(tasks[slots],minlength=5)
        root[dst]=root[src]
        slot[dst]=slot[src]
        units[dst]=units[src]=6

    def report(self):
        assert self.i==len(self.budget) and self.j==len(self.moves)
        t,src,dst=self.moves.T[:3]
        occupied=describe(self.at,self.steps,t,dst)
        original=describe(self.at,self.steps,t,src)
        return dict(copies=len(t),skipped=self.tape['skipped'],unacted=int(self.tail),
                    acted=self.tape['acted'],by_task=self.task.tolist(),cross_task=self.cross,
                    decisions=self.i,empty=int((self.budget[:,3]==0).sum()),
                    panels=self.check,estimated_duration=float(self.choices[:,2].mean()),
                    second=occupied,original=original)
