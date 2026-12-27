"""Offline reconstruction of the first 1,000 updates on 9,600 common inputs."""
from pathlib import Path
from itertools import permutations
import ast,json,sys
import numpy as np
import torch
from focus_subset import FILE,ARMS,AGES,BASE,KEYS,digest,prefix,extract,fingerprint
import focus_motion as motion
from actor_audit import inference,network
from reach_source import source
from steer_source import ORIGINAL
from state_risk import load
from fork_head import load_frozen,representation
from sense_actor import head,coefficients,BUNDLE,FORK
from focus_live import direction

PACK='f5619ee1b71dee58b6740213ea7e8ed5340c4929924d2ab852f30ebb29ddf988'
REF='44d689ac05bb7a37e5d658958eab8ef55da430cb71e55ead42e406213d58d7d2'
HERE=Path(__file__).resolve().parent
DEN=32*8192*100


def windows(raw):
    # Compare disjoint 100-update five-task windows with the cumulative audit and risk ledger.
    lines=raw.decode().splitlines()
    get=lambda p:{int(s.split()[1]):ast.literal_eval(s.split(' ',2)[2].split(' lr ')[0])
                  for s in lines if s.startswith(p+' ') and int(s.split()[1])<=32000}
    audit=get('AUDIT')
    five=get('FIVE_WINDOW')
    risk=get('RISK_WINDOW')
    assert list(audit)==list(range(32,32001,32))
    assert list(five)==list(risk)==list(range(3200,32001,3200))
    rows=[]
    prev=np.zeros(5)
    for k in five:
        a=np.array(five[k])
        z=np.array(audit[k])
        fault,done,abnormal,success,clip=z-prev
        prev=z
        assert a.shape==(5,5) and (a[:,:4]>=0).all() and np.equal(a[:,:4],a[:,:4].round()).all()
        steps,n,clean,bad=a[:,:4].sum(0)
        assert steps==DEN and n==done and fault==clip==0 and 0<=abnormal<=bad
        assert clean<=success<=clean+bad and n>=clean+bad
        for t,r in enumerate(risk[k]):
            assert r['steps']==a[t,0] and r['done']==a[t,1]
            assert r['failed']==a[t,1]-a[t,2] and r['failed']>=a[t,3]
        by=a[:,:4].astype(int)
        timeout=by[:,1]-by[:,2]-by[:,3]
        assert min(timeout)>=0
        rows.append(dict(at=k//32,steps=int(steps),done=int(n),success=int(clean),safety=int(bad),
                         timeouts=int(n-clean-bad),abnormal=int(abnormal),simultaneous=int(success-clean),
                         tasks=np.column_stack((by,timeout)).tolist()))
    return rows


def decomposition(before,after,old_with_new_norm,new_with_old_norm):
    """Average over all 6 orders of swapping learned weights, input normalization, and noise."""
    x,s=before
    y,z=after
    a=old_with_new_norm
    b=new_with_old_norm
    mu={(0,0):x,(1,0):b,(0,1):a,(1,1):y}
    values={(i,j,k):motion.clipped(v,sig)[0]/s[:7] for (i,j),v in mu.items() for k,sig in enumerate((s,z))}
    total=values[1,1,1]-values[0,0,0]
    parts=torch.zeros((3,*total.shape),device=total.device,dtype=total.dtype)
    for order in permutations(range(3)):
        flag=[0]*3
        for j in order:
            left=values[tuple(flag)]
            flag[j]=1
            parts[j]+=(values[tuple(flag)]-left)/6.
    torch.testing.assert_close(parts.sum(0),total,atol=1.e-12,rtol=0.)
    mass=total.square().sum()
    assert mass>0
    fraction=(parts*total).sum((1,2))/mass
    assert abs(float(fraction.sum())-1.)<1.e-10
    by_joint=total.square().sum(0)/mass
    assert abs(float(by_joint.sum())-1.)<1.e-10
    return total,dict(share=fraction.tolist(),joint_share=by_joint.tolist(),
                      joint_signed=total.mean(0).tolist(),joint_rms=total.square().mean(0).sqrt().tolist())


def size(v):
    return float(v.square().sum(1).mean().sqrt())


def direction_test(d,u):
    assert d.shape==u.shape and d.shape[1]==7
    dot=(d*u).sum(1)
    return dict(dot=float(dot.mean()),outward=float((dot>0.).double().mean()),
                cosine=float(dot.mean())/(size(d)*size(u)),rms=size(u))


def metrics(before,after,a,b,u0,um,uv,ut,task):
    # um uses the new mean but the old value and hazard. uv does the opposite.
    x,s=before
    y,z=after
    d,comp=decomposition(before,after,a,b)
    old=motion.measure(before,after,u0,task)[0]
    assert abs(size(d)-old['executed7']['motion'])<1.e-10
    pre=motion.clipped(*before)[0]/s[:7]
    post=motion.clipped(*after)[0]/s[:7]
    inside=motion.clipped(x+s*u0,s)[0]/s[:7]-pre
    assert abs(direction_test(d,inside)['cosine']-old['executed7']['cosine'])<1.e-10
    # Evaluate a single local correction against a fixed realized drift, in baseline SD units.
    contact=lambda v:(motion.clipped(y+z*v,z)[0]/s[:7]-post)
    acts=[contact(r) for r in (u0,um,uv,ut)]
    pressure={label:direction_test(d,r) for label,r in zip(('initial','mean','value','current'),acts,strict=True)}
    move=acts[-1]-acts[0]
    left=(acts[1]-acts[0]+acts[3]-acts[2])*.5
    right=(acts[2]-acts[0]+acts[3]-acts[1])*.5
    torch.testing.assert_close(left+right,move,rtol=0.,atol=1.e-12)
    work=[float((v*d).sum(1).mean()) for v in (left,right)]
    assert abs(pressure['current']['dot']-pressure['initial']['dot']-sum(work))<1.e-10
    return dict(parts=comp,angles=pressure,interaction=work,original=old,sd=z.tolist(),
                gripper_shift=float(((y[:,7]-x[:,7])/s[7]).mean()),
                prior_rms=size(pre),post_rms=size(post),
                shrink=float(-(d*pre).sum()/pre.square().sum()),
                task_rms=[size(d[task==j]) for j in range(5)])


@torch.inference_mode()
def run(root):
    torch.set_num_threads(2)
    torch.manual_seed(891)
    file=Path(FILE)
    assert digest(file)==PACK and digest(Path('focusMotion73.json'))==REF
    saved=torch.load(file,map_location='cpu',weights_only=True)
    ref=json.loads(Path('focusMotion73.json').read_bytes())
    assert ref['code']==digest(HERE/'focus_motion.py') and ref['inputs']==motion.INPUT
    obs,age,task=motion.inputs(root)
    net=network(obs)
    path,r=source(root,ORIGINAL)
    assert digest(path)==r['sha']==BASE
    first=load(path)
    init=first['actor_state_dict']
    x,s=inference(net,obs,init)
    critic=motion.value_network(obs)
    cloud=obs['perception'].reshape(len(obs),768,3)[:,::16].flatten(1)
    rho=load_frozen(Path('anchor85pilot/forkhead76.pt'),FORK,'cpu')['model']
    frozen=head(Path('Sensitivity88v1Sealed.pt'),'cpu')

    def values(params):
        critic.load_state_dict(params,strict=True)
        value=torch.cat([critic(chunk) for chunk in obs.split(1024)]).flatten()
        risk=representation(rho,torch.cat((obs['policy'],cloud),1),value,age)[:,256:258]
        return value,risk

    def advice(mu,features):
        v,p=features
        b=coefficients(frozen,obs['policy'],mu.float(),v,p,age,task)
        return direction(b)[0]

    start=values(first['critic_state_dict'])
    u0=advice(x,start)
    rows={}
    for m in ARMS:
        z=saved[m]
        folder=root/'transport50/review'/f'renew76{m}'/'73000/growtree_five_4096_0'
        raw=(folder/'prefix.log').read_bytes()
        paths,stamp=prefix(raw)
        assert z['stamp']==stamp and tuple(paths)==tuple(z['records'])==AGES and tuple(z['params'])==AGES[:-1]
        log=windows(raw)
        info=rows[m]=dict(stamp=stamp,windows=log,records=z['records'],drift={})
        for k in AGES:
            meta=z['records'][k]
            assert meta['age']==k and meta['adam']==20*(k+1)
            if k==73000:
                path=folder/paths[k].name
                signed,w=extract(path,k)
                assert meta==signed and meta['sha']==ref['rows'][m]['sha']
            else:
                w=z['params'][k]
            assert fingerprint(w)==meta['weights']
            trained=w['actor_state_dict']
            a,_=inference(net,obs,init,trained)
            b,_=inference(net,obs,trained,init)
            y,r=inference(net,obs,trained)
            now=values(w['critic_state_dict'])
            q=metrics((x,s),(y,r),a,b,u0,advice(y,start),advice(x,now),advice(y,now),task)
            info['drift'][k]=q
            if k==73000:
                assert q['original']==ref['rows'][m]['metrics'][0]
                assert q['sd']==ref['rows'][m]['sd']
    return dict(extract=digest(HERE/'focus_subset.py'),compute=digest(Path(__file__)),
                rows=rows,ages=AGES,pack=PACK,reference=REF,inputs=motion.INPUT,start=BASE,
                sd=s.tolist(),samples=len(task),budget=DEN)


if __name__=='__main__':
    assert len(sys.argv)==2
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,allow_nan=False,separators=(',',':')))
