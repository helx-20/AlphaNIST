"""Four 86k restarts, calibrated inclusion, independent dual check and the 96-pool admission rule."""
from center_train_build import original,derive,PARENTS,RULES,write,gate
import os,sys,subprocess,tempfile
from pathlib import Path
from hashlib import sha256


RUN="""
import sys,torch,numpy as np
from importlib import import_module
from search_trial import Trial
import more_plan as p
import packet_rollout as base
tag=sys.argv[1]
k=int(sys.argv[2])
s,o=k-4,1000*(k-84)
name='wpick'
parent='wpick' if tag in ('stickww','keepwm') else 'mixed'
state=import_module(name+'_state')
assert state.SEEDS==p.SEEDS==(s,s+1)
assert state.AGES==p.AGES==((k+1)*1000,(k+2)*1000)
for suffix in ('_review','_replay','_transfer'):
    import_module(name+suffix)
assert p.RECEIPT['dataset']==parent and state.PARENTS[tag]==p.RECEIPT
for n in (36,1000,2000):
    age=k*1000+n
    u=36 if n==36 else 2000
    t=Trial('growplain',s,u)
    assert state.ident(tag,age)==(t.stem,u,'control')==(f'{tag.capitalize()}GrowplainS{s}U{u}',u,'control')
    line=f'VERIFIED /dir/model_{age}.pt {128*n} {128*n+15}\\n'.encode()
    assert state.cut(line+b'trail',age)==line
for step in range(1,2001):
    assert base.number(step)==np.random.default_rng([977512,step+o]).integers(4)
    for j in (0,1):
        assert base.local(step,j)==10000000+100*(step+o)+19*j
        if tag in state.METHODS:
            from wpick_rollout import selector
            P,v=selector(step,j,16)
            r=np.random.default_rng([118840,step+o,j])
            assert np.array_equal(P,r.permutation(64)) and v==r.random()
assert int(base.indices(np.arange(4096),1).min())==0
from wpick_rollout import focus
from wpick_replay import verify_step
from pick_select import systematic,proportional
if tag.startswith('keep'):
    from center_train_audit import confirm
rng=np.random.default_rng(72)
for n in (48,4096):
    w=rng.uniform(.4,2.1,(4*n,32))
    a=rng.normal(size=w.shape)
    a[:,0]-=np.exp(rng.normal(size=4*n))
    aux=np.stack((w.sum(1),a.sum(1),(a**2).sum(1),w.max(1)),1)
    q=focus(aux)
    score=aux[:,0]*np.linalg.norm(a-a.mean(),axis=1)/32.
    lower=np.maximum(.125,w.max(1)/11.16)
    v=proportional(score,lower)
    if tag.startswith('keep'):
        assert np.max(np.abs(q-v))>1.e-5
        np.testing.assert_allclose(q@aux[:,1],aux[:,1].sum()/4.,atol=1.e-8,rtol=1.e-11)
        assert confirm(q,aux[:,1],score,lower)<2.e-5
        for bad in (v,np.full_like(v,.25),np.zeros_like(v)):
            try:
                confirm(bad,aux[:,1],score,lower)
            except AssertionError:
                pass
            else:
                raise AssertionError('bad probability')
    else:
        np.testing.assert_allclose(v,q,atol=1e-12)
    P,u=selector(101,1,n)
    j=systematic(q,P,u)
    groups=torch.zeros((2,2,5),dtype=torch.int64)
    groups[:,0,0]=torch.tensor([n*32,n*96])
    row=dict(step=101,ids=torch.from_numpy(j.astype(np.int32)),pi=torch.from_numpy(q),aux=torch.from_numpy(aux),
             offset=u,groups=groups,fixed='1'*64,avg=-.1,sd=.5,mass=32*n,weight=32*n,
             original=n*32,square=32*n,maximum=2.5)
    ok,_=verify_step(row,'focus',1,101,n)
    assert ok.shape==(128,n)
    row['ids'][0]=row['ids'][1]
    try:
        verify_step(row,'focus',1,101,n)
    except AssertionError:
        pass
    else:
        raise AssertionError('repeated id')
print('OK',tag,k,flush=True)
"""


def conditions():
    z={f'M_R_{a}_{b}':dict(lo=-.4,hi=-.2,point=-.3) for a in ('sweep','mini','update') for b in ('variance','error')}
    d=dict(seed=1188096,boots=10000,paired=96,family=120,items=dict(z),missing=list(range(114)))
    assert gate(d)
    for name in z:
        d['items'][name]=dict(lo=-.3,hi=0,point=-.1)
        assert gate(d)==('update' in name)
        d['items'][name]=dict(lo=0.,hi=.3,point=.15)
        assert gate(d)==('update' in name)
        d['items'][name]=dict(lo=.0001,hi=.3,point=.15)
        assert not gate(d)
        d['items'].pop(name)
        d['missing'].append(name)
        assert not gate(d)
        d['missing'].pop()
        d['items'][name]=z[name]
    assert gate(d)


def main():
    conditions()
    for tag in PARENTS:
        t,q=derive(tag,86,'f'*40)
        assert t['reach.json']==original(PARENTS[tag])[0]['reach.json']
        policy=original('wpick')[0]
        for f in ('weighted_ppo.py','packet_rollout.py','commit_guard.py','grow_source.py','pool_schedule.py'):
            assert t[f]==policy[f]
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            write(folder/'train',t,True)
            write(folder/'proof',q,True)
            env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(folder/'proof',folder/'train',
                     Path.cwd()/'auditreachgrowplain84v1r1'))),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2')
            subprocess.run([sys.executable,'-c',RUN,tag,'86'],env=env,cwd=tmp,check=True)
    print('four parents and arms, 24 gate cases, draws, dual bounds and 2,000 steps verified')


if __name__=='__main__':
    main()
