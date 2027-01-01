"""Masked task-uniform target. The proposal is fixed before the first reset."""
import os
from pathlib import Path
import torch
from initial_mask import read
from stable_engine import digest

CERT='63ced9898430846558861e9382797f93da7394ffd276be57e7ee205bf3b2c7d1'
METHODS=('base','rows','risk','both','root','turn')


def method():
    k=os.environ['CLEAN_METHOD']
    assert k in METHODS
    return k


def law(cells,risk,excluded,kind):
    assert kind in METHODS and cells.shape==risk.shape==excluded.shape and cells.ndim==1
    assert cells.dtype==torch.long and risk.dtype==torch.float64 and excluded.dtype==torch.bool
    assert torch.isfinite(risk).all() and (risk>=0).all() and (risk<=1).all()
    t=cells%5
    n=torch.bincount(t[~excluded],minlength=5)
    assert n.min()>0
    p=(~excluded)*(.2/n[t].double())
    score=risk.sqrt() if kind in ('root','turn') else risk
    if kind in ('base','rows'):
        q=p.clone()
    else:
        assert (score*p).sum()>0
        q=.5*p+.5*p*score/(p*score).sum()
    for a in (p,q):
        assert torch.equal(a==0,excluded) and abs(float(a.sum())-1.)<1e-12
    assert (q>=.5*p).all()
    cdf=q.cumsum(0)
    assert abs(float(cdf[-1])-1)<1.e-10
    cdf[int(torch.where(q>0)[0][-1]):]=1.
    assert torch.equal(cdf.diff(prepend=cdf.new_zeros(1))>0,~excluded)
    torch.testing.assert_close(torch.bincount(t,weights=q*ratio(p,q)),torch.full((5,),.2,dtype=torch.float64),rtol=0,atol=1.e-12)
    return p,q,cdf


def ratio(p,q):
    return p/torch.where(q>0,q,torch.ones_like(q))


def make(cells,risk):
    bad,row=read(Path(os.environ['MASK_DIR']),0,CERT)
    assert row['drop']==17 and len(cells)==262144
    return law(cells,risk,bad,method())


def start(target,trial):
    from pool_runtime import BANK
    from run_event import event
    from target_training import fingerprint
    proof=os.environ.get('CLEAN_SCORE_SHA','-')
    if method() in ('base','rows'):
        assert proof=='-'
        risk=torch.ones(len(target.bank['cells']),dtype=torch.float64)
    else:
        src=Path(os.environ['CLEAN_SCORE'])
        assert digest(src)==proof
        doc=torch.load(src,map_location='cpu',weights_only=True)
        assert doc['bank']==BANK and doc['screen']==CERT
        risk=doc['scores']
    target.start_pool(risk,proof,0.,trial.name,None)
    target.proposal.update(screen=CERT,variant=method(),global_mass=(1. if method() in ('base','rows') else .5))
    d=target.draw
    assert not (d.p[target.first.to(d.p.device).long()]==0).any()
    event('CLEAN_TARGET',target.seed,method(),CERT,proof,fingerprint([d.p,d.q]))


def before_reset(target,name,model):
    from target_training import fingerprint
    from run_event import event
    d=target.draw
    assert d.total==d.tick==0 and not d.at and not d.order and len(d.tables)==1
    assert model is None and torch.equal(d.tables[0],d.q)
    assert torch.equal(ratio(d.p,d.q).float(),d.ratio)
    assert int((d.p==0).sum())==int((d.q==0).sum())==17
    assert (d.p<=d.q*2).all() and d.ratio.max()<=2.
    assert (d.cdf.diff()>=0).all() and d.cdf[-1]==1
    target.origin=name
    event('CLEAN_TABLE',target.seed,fingerprint([d.p,d.q]),fingerprint([d.ratio]))


def first_batch(target,slots,lineage,weight,age):
    from run_event import event
    from target_training import fingerprint
    d=target.draw
    assert d.tick==0 and d.total==4096 and not age.any() and (lineage==1).all()
    assert len(d.tape)==len(d.requests)==1
    u=d.tape[0][:4096].cpu()
    ids=torch.searchsorted(d.cdf.cpu(),u,right=True)
    assert torch.equal(target.first,ids) and torch.equal(slots.cpu(),ids)
    assert torch.equal(d.requests[0][:,0].cpu(),torch.arange(4096,device='cpu'))
    assert torch.equal(d.requests[0][:,1].cpu(),ids)
    assert torch.equal(weight.cpu(),d.ratio.cpu()[ids]) and weight.min()>0
    event('CLEAN_FIRST',target.seed,fingerprint([u]),fingerprint([ids]),fingerprint([weight]))


class Frozen:
    def __init__(self,trial,target,device,seed):
        self.draw=target.draw
        self.seed=seed
        self.trial=trial
    def observe(self,*args):pass
    def close(self,*args):pass
    def update(self,tick):
        assert tick==self.draw.tick and not self.draw.at
    def finish(self):
        assert self.draw.tick==self.trial.updates*32 and not self.draw.at
        assert not (self.draw.counts[self.draw.p==0]).any()
        print('CLEAN_FROZEN',self.seed,self.draw.tick,self.draw.total,flush=True)
