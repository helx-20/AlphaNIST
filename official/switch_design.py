"""Reconstruct only the recorded supplemental first actions. Keep the actor out of the probe."""
from pathlib import Path
import sys,torch,json
import numpy as np
from case_check import joined,SEEDS,digest
from case_card import original
from case_original import collect
from nudge_design import BASE,geometry,delta,limits,solve,USD,draw
from guard import limits as cap
from case_lift import BLOCK,BANK

REPLICA=8
RNG=120261
AXES=((0,0.),(0,.25),(0,-.25),(1,.25),(1,-.25),(2,.25),(2,-.25))
COUNT='fe5153ee76abb24d9102a4d85d96bc18a26aac6f9d26b86f34ee5f03fc090f4f'


def restricted(state,disp,u,lim):
    """Hold world orientation fixed, use the minimum joint increment at each iteration."""
    s=state.astype(float)
    hx,hr,_=solve(s,u)
    target=hx+disp
    assert disp.shape==hx.shape
    locked=np.minimum(s[:,13:20]-lim[0],lim[1]-s[:,13:20])<.004
    assert locked.sum(1).max()<=1
    if np.any(disp):
        for i in range(6):
            x,r,_=solve(s,u)
            moment=delta(x,r,target,hr)
            if np.abs(moment).max()<1e-8:
                break
            step=1.e-6
            panel=np.repeat(s,7,axis=0)
            panel[:,13:20]+=np.tile(np.eye(7)*step,(len(s),1))
            y,w,_=solve(panel,u)
            jac=delta(x.repeat(7,0),r.repeat(7,0),y,w).reshape(-1,7,6).transpose(0,2,1)/step
            jac*=~locked[:,None,:]
            dq=(np.linalg.pinv(jac,rcond=1.e-9)@moment[:,:,None])[:,:,0]
            assert np.max(np.abs(dq))<.05
            s[:,13:20]+=dq
    out=s.astype(state.dtype)
    assert np.array_equal(out[:,:13],state[:,:13]) and np.array_equal(out[:,20:],state[:,20:])
    assert np.all(out[:,13:20]>=lim[0]) and np.all(out[:,13:20]<=lim[1])
    assert np.array_equal(out[:,13:20][locked],state[:,13:20][locked])
    err=delta(*solve(out,u)[:2],target,hr)
    pos=np.linalg.norm(err[:,:3],axis=1)
    angle=np.linalg.norm(err[:,3:],axis=1)/100
    assert pos.max()<.001 and angle.max()<2.e-6
    return out,pos,angle


def panel(root,lab):
    z,_=collect(root)
    tab=original(z)
    assert digest(BASE/'caseCount119.json')==COUNT
    rec=json.loads((BASE/'caseCount119.json').read_bytes())['detail']
    first=(z['n'][...,6]==1)&(z['a'][...,6]==1)
    group=z['slotid']
    select=np.unique(group[first])
    assert len(select)==20 and first.sum()==35
    include=np.isin(group,select)
    label=[]
    inputs=[]
    cells=[]
    actions=[]
    proofs=[]
    for j,seed in enumerate(SEEDS):
        path=root/'fiveBanks'/str(seed)/'bank.pt'
        bank=torch.load(path,weights_only=True,map_location='cpu')
        h=digest(path)
        for b,(old,q,proof) in enumerate(joined(root,seed)):
            assert len(proof)==3 and all(r['bank']==h for r in proof)
            proofs.append([r['data'] for r in proof])
            np.testing.assert_array_equal(np.asarray(old['outcome']),z['y'][j,b,:,6,:])
            np.testing.assert_array_equal(np.asarray(old['slots']),z['slot'][j,b])
            for i in np.flatnonzero(include[j,b]):
                idx=(j,b,i)
                t=tab.get(idx)
                at=group[idx]
                num=next(r['anon'] for k,r in tab.items() if group[k]==at)
                card=rec[t['number']-1] if t else None
                if card:
                    assert card['number']==t['number'] and card['anon']==num
                pos=old['slots'][i]
                inputs.append(bank['state'][pos])
                cells.append(int(bank['cells'][pos]))
                a=q['policy']
                action=a['aux'][a['b'][i],7:]
                actions.append(torch.from_numpy(action.copy()))
                def peak(m):
                    return float(q[m]['x'][q[m]['b'][i],7])
                row=dict(key=int(num),case=card['number'] if card else 0,first=bool(first[idx]),
                         orig=int(z['a'][idx+(6,)]),task=int(i//BLOCK),step=int(a['n'][i]),
                         replay=int(a['code'][i]),force=[peak(m) for m in ('policy','open','close')],
                         witness=int(t['witness']) if t else None)
                assert (row['force'][0]>50)==first[idx]
                if first[idx]:
                    assert row['step']==row['replay']==1 and card['exact']
                label.append(row)
    s=torch.stack(inputs).numpy()
    c=np.array(cells,dtype=np.int64)
    act=torch.stack(actions)
    assert len(s)==include.sum() and torch.isfinite(act).all()
    assert torch.all(act[:,:7].abs()<=cap('cpu',.9)+1.e-5)
    assert [a['task'] for a in label]==(c%5).tolist()
    assert sum(x['first'] and x['witness']!=4 for x in label)==26
    u=geometry(lab)[0]
    h,r,_=solve(s,u)
    lim=limits(lab/USD)
    states=[]
    for axis,d in AXES:
        direction=r[:,:,axis] if axis!=2 else np.array([0.,0.,1.])
        shift,_,_=restricted(s,np.broadcast_to(d*direction,(len(s),3)),u,lim)
        states.append(shift)
    assert np.array_equal(s,states[0])
    rng=np.random.default_rng(RNG)
    keys=sorted(set(x['key'] for x in label))
    # Place all observed actions from a single initial state into exactly the same lanes.
    order=np.array([q['key'] for q in label])
    same=[np.flatnonzero(order==k) for k in keys]
    assert len(same)==20
    mx=max(map(len,same))
    groups=np.array([a[np.arange(mx)%len(a)] for a in same],np.int64)
    active=np.array([np.arange(mx)<len(a) for a in same])
    assert np.array_equal(np.sort(groups[active]),np.arange(len(label)))
    assert np.array_equal(s[groups],np.repeat(s[groups[:,:1]],mx,axis=1))
    lanes=np.full((len(keys),REPLICA),-1,np.int64)
    for t in range(5):
        subset=np.flatnonzero(c[groups[:,0]]%5==t)
        seq=rng.permutation(BLOCK)+t*BLOCK
        lanes[subset]=seq[:len(subset)*REPLICA].reshape(len(subset),REPLICA)
    assert len(np.unique(lanes))==lanes.size and lanes.min()>=0
    pad=root/'target20'/'pool62'/'shared.pt'
    assert digest(pad)==BANK
    b=torch.load(pad,weights_only=True,map_location='cpu')
    return dict(states=torch.from_numpy(np.stack(states)),cells=torch.from_numpy(c),labels=label,
        actions=act,source=proofs,keys=keys,design=digest(Path(__file__)),pad=torch.from_numpy(draw(b['cells'],RNG)),
        groups=torch.from_numpy(groups),active=torch.from_numpy(active),lanes=torch.from_numpy(lanes))


if __name__=='__main__':
    torch.set_num_threads(2)
    r,l=map(Path,sys.argv[1:3])
    d=panel(r,l)
    base=r/'case120switch'
    base.mkdir(exist_ok=True)
    out=base/'designa.pt'
    with out.open('xb') as f:
        torch.save(d,f)
    print('DESIGN',digest(out),d['groups'].shape,len(d['labels']))
