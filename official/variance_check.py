"""Rebuild the three pre-action schedules independently, then authenticate the per-step archive."""
import numpy as np
import torch
from refit_check import Replay
from refit_head import PRICE,extend
from fork_head import representation,predict_xy
from sense_actor import BUNDLE,coefficients
from stream_order import FIRST,FULL,POP,REF,ROOM
from variance_order import LAST,LIMIT,CHECK,CLOCK,NAMES
from variance_tape import WIDTH
from stream_evidence import inspect
from state_risk import digest


class VerifyVariance(Replay):
    names=NAMES

    def __init__(self,j):
        self.j=j
        self.ties,self.blocked,self.eligible,self.short=np.zeros((4,len(NAMES)),np.int64)

    def forecast(self,z,pool,age,w,head,audit):
        pred=z['pred'].numpy()
        full=z['scores'].numpy()
        assert pred.shape==(FULL,2) and np.isfinite(pred).all()
        assert full.shape==(FULL,3) and np.isfinite(full).all()
        p,q=[z[k].numpy() for k in ('risk','norm')]
        assert p.shape==q.shape==(FULL,)
        assert ((p>=0.)&(p<=1.)&(q>=0.)).all()
        h,d=pred[pool].T
        assert ((h>0.)&(d>=1.)&(d<=350.)).all()
        assert np.array_equal(full[:,0],1.+1.e6*q) or np.allclose(full[:,0],1.+1.e6*q,rtol=1.e-14,atol=0.)
        np.testing.assert_allclose(full[:,1],1.+p*(1.-p),rtol=1.e-14,atol=0.)
        np.testing.assert_allclose(full[pool,2],h*w**2-PRICE*d,rtol=2.e-12,atol=1.e-7)
        gap=0.
        if audit:
            np.testing.assert_array_equal(z['age'][pool],age)
            loc=self.j.at(z['t'],pool)
            np.testing.assert_array_equal(z['task'][pool],self.j.task[self.j.slot[loc]])
            assert z['x'].shape==(FULL,294) and z['mu'].shape==(FULL,8)
            assert z['value'].shape==(FULL,) and z['beta'].shape==(FULL,44)
            assert all(torch.isfinite(z[k]).all() for k in ('x','value','mu','beta'))
            np.testing.assert_allclose(q,(z['beta'].numpy()**2).sum(1),rtol=1.e-13,atol=0.)
            # The independently replayed GPU inputs are checked bit-for-bit outside this CPU pass.
            old,new=head
            f=representation(old['model'],z['x'][pool],z['value'][pool],torch.from_numpy(age))
            y=predict_xy(new['params'],extend(f,torch.from_numpy(age)))
            gap=float((y.log()-z['pred'][pool].log()).abs().max())
            assert np.isfinite(gap) and gap<.1
        else:
            assert not set(z).intersection({'x','value','mu','beta','age','task'})
        return h,d,full,gap

    def choose(self,z,age,free,full,cap):
        assert len(age)==POP and free.shape==full.shape==(POP,3)
        taken=np.zeros_like(free)
        for j in range(3):
            fit=np.flatnonzero((age>=8)&(age<=128)&free[:,j])
            order=fit[np.lexsort((fit,-full[fit,j]))]
            tie=bool(0<cap<len(fit) and full[order[cap-1],j]==full[order[cap],j])
            assert tie==z['ties'][j] and len(fit)==z['eligible'][j]
            pos=order[full[order,j]>0.]
            taken[pos[:cap],j]=True
            if z['t']>=FIRST:
                self.ties[j]+=int(tie)
                self.blocked[j]+=min(cap,len(fit))-min(cap,len(pos))
                self.eligible[j]+=len(fit)
                self.short[j]+=max(0,cap-len(fit))
        return taken

    def predict(self,d,h,w):
        return np.column_stack((d,h*w**2))

    def verify(self,f,quota,count,cursor):
        assert f['parts'].shape==(cursor,2,2)
        assert not self.blocked[:2].any()
        np.testing.assert_array_equal(np.asarray(count)+self.short+self.blocked,np.full(3,quota))
        return dict(ties=self.ties,eligible=self.eligible,short=self.short,blocked=self.blocked)


def read_tape(path,meta):
    assert path.stat().st_size==meta['bytes'] and digest(path)==meta['sha']
    pack=torch.load(path,map_location='cpu',weights_only=True)
    k,n,y=pack['keys'],pack['span'],pack['rows']
    assert k.shape==n.shape==(meta['paths'],) and y.shape==(meta['rows'],WIDTH)
    assert n.dtype==k.dtype==torch.long and y.dtype==torch.float32
    assert ((n>0)&(n<=350)).all() and len(k)==len(k.unique()) and int(n.sum())==len(y)
    assert torch.isfinite(y).all() and (y[:,2470:2478]>0.).all()
    return pack


def sequence(tape,start,first):
    n=tape['span']
    assert start.shape==first.shape==n.shape
    assert ((start>=0)&(start+n<=350)).all()
    idx=torch.repeat_interleave(torch.arange(len(n)),n)
    offset=torch.arange(int(n.sum()))-(n.cumsum(0)-n)[idx]
    rows=tape['rows']
    assert torch.equal(rows[:,-3],start[idx]+offset)
    assert torch.equal(rows[:,-2],(first[idx]+offset)%32)


def validate_tapes(folder,r,f):
    assert r['rows']==f['tape_info'] and set(r['rows'])=={'pairs','reference'}
    def load(name):
        p=folder/f"rows-{name}-{r['index']}-{r['rank']}.pt"
        return read_tape(p,r['rows'][name])
    base=load('reference')
    ref=f['reference']
    assert torch.equal(base['keys'],ref['birth']*FULL+ref['lane'])
    assert torch.equal(base['span'],ref['steps'])
    sequence(base,torch.zeros_like(ref['birth']),ref['birth'])
    del base
    pair=load('pairs')
    n=r['union']
    assert torch.equal(pair['keys'],torch.arange(n*2))
    p=[z for z in f['panels'] if z['t'] in CLOCK]
    when=torch.cat([torch.full_like(z['ages'],z['t']) for z in p]).repeat_interleave(2)
    age=torch.cat([z['ages'] for z in p]).repeat_interleave(2)
    prefix=torch.minimum(age,when%32)
    for key,x in [('age',age),('prefix',prefix),('clock',when),('span',prefix+f['steps'].flatten())]:
        assert torch.equal(x,pair[key]),key
    sequence(pair,age-prefix,when-prefix)
    first=pair['span'].cumsum(0)-pair['span']+prefix
    record=pair['rows'][first]
    for attr,values in [((2454,2462),[z['actions'] for z in p]),
                        ((2462,2470),[z['dist'][0] for z in p]),
                        ((2470,2478),[z['dist'][1] for z in p])]:
        lo,hi=attr
        assert torch.equal(record[:,lo:hi],torch.cat(values).reshape(-1,8))
    a,b=first[::2],first[1::2]
    assert torch.equal(record[::2,:2454],record[1::2,:2454])
    for t in range(1,25):
        use=prefix[::2]>=t
        if use.any():
            assert torch.equal(pair['rows'][a[use]-t,:-1],pair['rows'][b[use]-t,:-1])


def examine(folder,r,f,j,rec,head,pilot):
    assert r['sensor']==BUNDLE and r['backward']=='highest'
    q=inspect(r,f,j,8,head,pilot,VerifyVariance(j),limit=LIMIT,checks=CHECK,clock=CLOCK)
    n=int(((j.start>=FIRST)&(j.start<LAST)&j.on_pool).sum())
    assert q['denominator']==rec['new']==r['births'] and r['focus']==n and 0<n<=r['births']
    assert r['union']<=LIMIT*len(CLOCK)*3<=ROOM
    rec.update(full=rec['new'],new=n,rows=r['rows'],counts=r['counts'],union=r['union'],
               reference=r['refs'],quota=q['quota'],eligible=q['eligible'].tolist(),ties=q['ties'].tolist(),
               short=q['short'].tolist(),blocked=q['blocked'].tolist())
    q['denominator']=n
    validate_tapes(folder,r,f)
    return q


@torch.no_grad()
def exact(f,old,new,sensor,dev):
    assert torch.get_float32_matmul_precision()=='high'
    for z in f['panels']:
        x,v,m,a,k=(z[i].to(dev) for i in ('x','value','mu','age','task'))
        state=representation(old['model'],x,v,a)
        pred=predict_xy(new['params'],extend(state,a))
        beta=coefficients(sensor,x[:,:150],m,v,state[:,256:258],a,k)
        for field,y in [('beta',beta),('risk',state[:,258]),('pred',pred),('norm',beta.square().sum(1))]:
            assert torch.equal(y.cpu(),z[field]),(z['t'],field,float((y.cpu()-z[field]).abs().max()))
    assert len(f['panels'])==len(CHECK)
