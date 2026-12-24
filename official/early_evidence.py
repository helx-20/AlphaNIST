"""Audit early nominations from the complete pre-action panel; retain each unique source once."""
from hashlib import sha256
import numpy as np
import torch
from cycle_rule import REF,FULL,MAX,POP
from early_choice import RULES,PRICE,AGES,FLAGS

TASKS=('gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45')
CHANNELS=('raw','adam')
CREDIT=('full','suffix','prefix','cross')
OUTCOMES=('success','safety','timeout')


def signature(*arrays):
    h=sha256()
    for z in arrays:
        h.update(z.contiguous().numpy().tobytes())
    return h.hexdigest()


def outcome(x):
    assert x.ndim>=2 and x.shape[-1]==5 and x.dtype==np.bool_ and x.any(-1).all()
    bad=x[...,:3].any(-1)
    ok=x[...,3]&~bad
    timeout=x[...,4]&~bad&~ok
    assert (bad.astype(int)+ok+timeout==1).all()
    return bad.astype(int)+2*timeout.astype(int)


def binary(w,y,p):
    # The swap-invariant sum is a risk residual, not a measure of conditional diversity.
    y=np.asarray(y,dtype=float)
    assert w.shape==p.shape==(len(y),) and y.shape==(len(w),2)
    assert (w>0).all() and ((0<=p)&(p<=1)).all() and np.isin(y,[0.,1.]).all()
    a,b=y.T
    s=.25*w**2
    naive=s*((a-p)**2+(b-p)**2)
    split=s*(a-b)**2
    gap=2*s*(a-p)*(b-p)
    np.testing.assert_allclose(split+gap,naive,atol=1.e-14,rtol=5.e-14)
    return np.stack((split,gap,naive),1)


def reconstruct(p):
    assert all(torch.isfinite(v).all() for v in p.values())
    order=p['order']
    assert order.dtype==torch.long and torch.equal(order.sort().values,torch.arange(FULL))
    assert p['active'].dtype==torch.bool
    for k in ('active','origin','v','p','task','slot'):
        assert p[k].shape==(FULL,)
    assert p['x'].shape==(FULL,294) and p['prob'].shape==(FULL,3)
    assert p['grid'].shape==(FULL,4) and p['pred'].shape==(FULL,2)
    assert p['grid'].dtype==p['pred'].dtype==torch.double
    prob=p['prob']
    assert (prob>=0.).all() and (prob<=1.).all()
    torch.testing.assert_close(prob.sum(1),torch.ones_like(prob[:,0]),rtol=0,atol=4.e-7)
    torch.testing.assert_close(p['p'],prob[:,1:].sum(-1).clamp(0.,1.),rtol=0,atol=2.e-7)
    assert p['slot'].min()>=0 and p['slot'].max()<262144
    assert p['task'].min()>=0 and p['task'].max()<5 and p['task'].dtype==torch.long
    w=p['origin'].double().numpy()
    assert (w>0.).all() and (w<2.097).all()
    r=p['p'].double().numpy()
    assert ((r>=0.)&(r<=1.)).all()
    h,d=p['pred'].numpy().T
    assert (h>0.).all() and ((d>=1.)&(d<=350.)).all()
    price=w**2*h-PRICE*d
    wait=np.maximum(d,8.)
    scores=np.column_stack((w**2*h/wait,price,w**2*r*(1.-r)/wait,r*(1.-r)/wait))
    grid=p['grid'].numpy()
    np.testing.assert_allclose(scores,grid,rtol=3.e-12,atol=3.e-10)
    ids=order[REF*2:].numpy()
    assert len(ids)==POP
    pool=ids[p['active'].numpy()[ids]]
    k=min(MAX,len(pool))
    lists=[pool[:k]]
    for j,score in enumerate(grid.T):
        top=pool[np.argsort(-score[pool],kind='stable')[:k]]
        if j==1:
            top=top[score[top]>0]
        lists.append(top)
    src=np.unique(np.concatenate(lists))
    dst=order[REF:REF+len(src)].numpy()
    assert len(src)<=k*5<=REF and not np.intersect1d(src,dst).size
    use=np.stack([np.isin(src,v) for v in lists],1)
    assert use.shape==(len(src),len(RULES))
    return len(pool),src,dst,use


def gradients(ledger,raw,t):
    assert set(ledger)==set(CHANNELS)
    out=[]
    for key in CHANNELS:
        a=ledger[key]
        assert tuple(a['columns'])==CREDIT
        x=np.array(a['values'],float).reshape(-1,4)
        assert len(x)==len(raw) and np.isfinite(x).all() and (x[:,2]>=0.).all()
        assert (abs(x[:,0]-x[:,1:].sum(1))<=1.01e-10*(1+abs(x).sum(1))).all()
        if t==32:
            assert not x[:,2:].any()
        out.append(x)
    np.testing.assert_allclose(out[0][:,0],raw,atol=1.e-8,rtol=1.e-10)
    return np.stack(out,axis=1)


def inspect(r,f,pilot):
    t=AGES[r['index']%4]
    assert r['at']==t==f['age'] and r['price']==PRICE
    assert tuple(r['rules'])==RULES and tuple(f['flags'])==FLAGS
    p=f['panel']
    assert signature(p['order'])==r['order'] and signature(p['order'],p['origin'],p['task'])==r['assignment']
    n,src,dst,use=reconstruct(p)
    assert r['eligible']==n
    x=np.asarray(r['forks'],float).reshape(-1,8)
    assert len(x)==len(src) and np.isfinite(x).all()
    np.testing.assert_array_equal(use.astype(int),np.asarray(r['members'],int).reshape(-1,len(RULES)))
    for i,ids in enumerate((src,dst)):
        np.testing.assert_array_equal(f[('src','dst')[i]],ids)
        np.testing.assert_array_equal(x[:,i],ids)
    for a,b in [('x','x'),('key','slot'),('p','p'),('val','v')]:
        assert torch.equal(f[a],p[b][src])
    np.testing.assert_array_equal(x[:,2],p['task'][src])
    np.testing.assert_array_equal(x[:,3],p['origin'][src])
    np.testing.assert_array_equal(x[:,4:6],f['steps'])
    np.testing.assert_array_equal(x[:,7],p['pred'][src,1])
    assert f['steps'].dtype==torch.long and ((x[:,4:6]>=1)&(x[:,4:6]<=350-t)).all()
    assert f['adv'].shape==(len(x),2) and f['actions'].shape[:2]==(len(x),2)
    assert f['actions'].ndim==3 and f['actions'].shape[2]>0
    assert torch.isfinite(f['actions']).all() and torch.isfinite(f['adv']).all()
    assert len(f['dist'])==2
    for z in f['dist']:
        assert z.shape==f['actions'].shape and torch.isfinite(z).all()
        torch.testing.assert_close(z[:,0],z[:,1],rtol=0,atol=1.e-5)
    assert 0.<=f['gae_gap']<1.e-5 and (t<32 or f['gae_gap']==0.)
    if pilot:
        assert r['proof'] and r['proof'][0]['t']==0
        for z in r['proof']:
            assert 0<z['paths']<=REF+2*len(src) and z['full_gap']==0. and 0<=z['full_relative']<.001
    else:
        assert not r['proof']
    if pilot and t<32 and len(src):
        assert 0<=f['prefix_gap']<.004
    else:
        assert 'prefix_gap' not in f
    y=outcome(f['terminal'].numpy())
    assert y.shape==(len(src),2)
    task=x[:,2].astype(int)
    g=gradients(r['credit'],x[:,6],t)
    weight=x[:,3]
    b=binary(weight,y!=0,p['p'][src].double().numpy())
    ref=p['order'][:REF]
    lens=f['ref_time'].numpy()
    refy=outcome(f['ref_terminal'].numpy())
    assert lens.shape==refy.shape==(REF,) and lens.min()>=1 and lens.max()<=350
    np.testing.assert_array_equal(p['active'][ref],lens>t)
    a=r['reference']
    assert a['count']==REF and a['length']==lens.sum()
    weights=p['origin'][ref].double().numpy()
    np.testing.assert_allclose(a['weight'],weights.sum(),atol=1.e-12,rtol=1.e-13)
    wy=weights*(refy!=0)
    base=np.array([lens.mean(),a['variance']/REF,r['credit']['adam']['reference']/REF,wy.var(ddof=1)])
    assert np.isfinite(base).all()
    return dict(base=base,task=task,w=weight,d=x[:,4:6].mean(1),g=g,b=b,y=y,
                use=use,p=p['prob'][src].double().numpy()[:,1:],pred=p['pred'][src].numpy(),
                ref_y=refy,ref_w=weights,ref_d=lens,ref_task=p['task'][ref].numpy())
