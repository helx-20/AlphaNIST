"""Anchor the equal-budget extension to the uniform run, before entropy was turned off."""
import torch
from pathlib import Path

from state_risk import digest,load
from target_training import fingerprint
from run_event import event

NAME='flatplain'
SOURCE='SearchFlatplainS66U5000'
START='980e4ab22c2c194227ecb2b51b0823f31e5872f68061546f8f85f5a1f49a510c'
LR=5.0625003495952114e-05
TABLE='1ccc484f4963d579cd253277fb77e59354d5b358b825fa86f93a28f82120624e'
RATIO='b628624eed2bdb37f3b2046ae9031d0f23df329329e0103e4e9b1d17f7f54755'
PARENTS={NAME:dict(actor=START,lr=LR)}
SEEDS=(68,69)
PILOT=60
UPDATES=7000


def law(p,q,w):
    assert p.dtype==q.dtype==torch.float64 and w.dtype==torch.float32
    assert p.shape==q.shape==w.shape==(262144,)
    assert torch.equal(q,torch.full_like(q,1./262144))
    assert fingerprint([p,q])==TABLE
    assert torch.equal(w,(p/q).float()) and fingerprint([w])==RATIO


def before_first(target,slots,lineage,weight,age):
    d=target.draw
    assert target.method==NAME and target.seed in SEEDS and target.mode=='control'
    assert not d.tick and d.total==4096 and not d.at and not d.order
    assert len(d.tables)==len(d.tape)==len(d.requests)==1
    assert (lineage==1).all() and not age.any()
    p,q,w=d.p.cpu(),d.q.cpu(),d.ratio.cpu()
    law(p,q,w)
    assert torch.equal(d.cdf.cpu(),q.cumsum(0)) and torch.equal(d.tables[0],d.q)
    u=d.tape[0][:4096].cpu()
    # For a power-of-two uniform population this identity avoids a second CDF search.
    ids=(u*262144).long()
    assert torch.equal(ids,target.first) and torch.equal(ids,slots.cpu())
    assert torch.equal(d.requests[0][:,0].cpu(),torch.arange(4096,device='cpu'))
    assert torch.equal(d.requests[0][:,1].cpu(),ids) and torch.equal(w[ids],weight.cpu())
    event('FLAT_TABLE',target.seed,TABLE,RATIO)
    event('GROW_FIRST',target.seed,fingerprint([u]),fingerprint([ids]),fingerprint([weight]))


def origin(path):
    path=Path(path)
    assert path.name=='model_58000.pt' and digest(path)==START
    ck=load(path)
    assert ck['iter']==58000
    for k in ('actor','critic'):
        assert int(ck[k+'_state_dict']['obs_normalizer.count'])==9699459072
    opt=ck['optimizer_state_dict']
    assert [int(v['step']) for v in opt['state'].values()]==[1160020]*45
    assert [g['lr'] for g in opt['param_groups']]==[LR]
    return START
