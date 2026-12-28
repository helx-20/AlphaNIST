"""Direct repeated-slot draws and outcome pairing independent of the batched matrix path."""
import numpy as np
from four_scale_panel import compare,identity,ORDER,SEED

rnd=np.random.default_rng(9704)
labels=list(identity())
assert labels==['S4','P4','M4','MR4','S6','P6','M6','MR6']
assert set(identity().values())=={'g78r2','g78r3','q97plain88','q97mildbag88','q97backmild88',
                                'u97plain88','u97mildbag88','u97backmild88'}
slots=rnd.integers(0,8,(5,5,25))
y=rnd.integers(0,3,(*slots.shape,8),dtype=np.int8)
z=compare(y,slots,200)
key=['P4_P6','M4_M6','MR4_MR6','MR4_M4','MR4_P4','M4_P4','P4_S4','M4_S4','MR4_S4']
assert z['family']==9 and list(z['items'])==key
for m in ORDER:
    d=np.zeros((5,3,3),int)
    for idx in np.ndindex(slots.shape):
        d[idx[1],y[idx+(labels.index(m+'6'),)],y[idx+(labels.index(m+'4'),)]]+=1
    assert z['transitions'][m]=={'total':d.sum(0).tolist(),'by_task':d.tolist()}
rng=np.random.default_rng(SEED)
direct=np.zeros((200,8))
for b,t in np.ndindex((5,5)):
    group=slots[b,t]
    names=np.unique(group)
    for r in range(200):
        draw=rng.choice(names,size=len(names))
        ids=np.concatenate([np.flatnonzero(group==k) for k in draw])
        direct[r]+=(y[b,t,ids]==0).mean(0)*4
std=[]
for k in key:
    l,r=k.split('_')
    i,j=labels.index(l),labels.index(r)
    delta=((y[...,i]==0).mean()-(y[...,j]==0).mean())*100
    draws=direct[:,i]-direct[:,j]
    val=z['items'][k]
    np.testing.assert_allclose((val['pp'],val['se']),(delta,draws.std(ddof=1)),atol=1e-12)
    std.append((draws-delta)/draws.std(ddof=1))
np.testing.assert_allclose(z['critical'],np.quantile(np.max(np.abs(std),axis=0),.95))
assert all(z['items'][k]['joint'] is not None for k in key)
for v in compare(np.zeros_like(y),slots,100)['items'].values():
    assert v['joint'] is None and v['direction']=='undefined'
print('FOUR_PAIR_OK')
