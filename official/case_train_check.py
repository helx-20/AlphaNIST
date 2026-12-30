"""Validate each slot and both independent lane permutations before separating training exposure."""
from pathlib import Path
import sys,json
import torch
import numpy as np
from case_mechanics import layout,LANES,STREAMS,BASE,INITIAL,AUX,COLS,KEYS,N,BANK,EVAL,READER,digest
from pose_check import safety,metrics
from force_start_pose import xyz,TASKS,XY,TILT

SCAN='8f6c31a27ee14b5958e9ec5e7477a448a1d53a941c035357b46801e66e6f8a68'
NAMES=('first','second')
MODES=('open','close')


def inspect(q,bank,phase):
    assert phase in ['pilot','formal'] and q['phase']==phase
    assert q['bank']==BANK and q['collector']==SCAN and q['eval']==EVAL and q['reader']==READER
    assert q['initial']==list(INITIAL) and q['cols']==list(COLS) and q['aux']==list(AUX) and q['flags']==list(KEYS)
    assert tuple(bank['info']['tasks'])==TASKS
    cells=bank['cells'].numpy()
    state=bank['state'].numpy()
    assert cells.shape==(N,) and state.shape==(N,72) and np.isfinite(state).all()
    pose=np.column_stack(xyz(state,cells))
    events=[]
    proof=[]
    for j,k in enumerate(STREAMS):
        slots,valid=layout(cells,k)
        count=1 if phase=='pilot' else len(slots)
        modes=[]
        for l,m in enumerate(MODES):
            out=[]
            for i in range(count):
                r=q['rows'][(j*count+i)*2+l]
                assert (r['order'],r['index'],r['mode'])==(k,i,m)
                s=slots[i]
                use=valid[i]
                np.testing.assert_array_equal(r['slot'].numpy(),s)
                np.testing.assert_array_equal(r['used'].numpy(),use)
                y,p,x,a,lim=[r[z].numpy() for z in ('y','start','post','aux','limit')]
                assert y.shape==(LANES,len(KEYS)) and y.dtype==np.bool_ and not y[:,-1].any()
                assert p.shape==(LANES,len(INITIAL)) and x.shape==(LANES,len(COLS))
                assert a.shape==(LANES,len(AUX)) and lim.shape==(LANES,7)
                assert (a[:,7:14]==0).all() and (a[:,14]==(1 if m=='open' else -1)).all()
                assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in (p,x,a,lim)) and (lim>0).all()
                post=metrics(x)
                bit=safety(x,post)
                np.testing.assert_array_equal(bit,y[:,2:5])
                np.testing.assert_array_equal((np.abs(a[:,:7])>1).any(1),y[:,1])
                np.testing.assert_allclose(p[:,10:13],state[s,59:62],atol=2e-5,rtol=0.)
                # CPU xyz normalizes the source quaternion. The scene applies it directly.
                # Bound the radius check by a world-coordinate allowance plus a relative term.
                np.testing.assert_allclose(np.linalg.norm(p[:,:2],axis=1),pose[s,0],atol=1e-5,rtol=5e-5)
                np.testing.assert_allclose(p[:,2],pose[s,1],atol=3e-5,rtol=0.)
                proof.append(f"MECH_BATCH {k} {i} {m} {int(use.sum())} {y[use].sum(0).tolist()}")
                out.append(dict(slot=s[use],lane=np.flatnonzero(use),start=p[use],post=x[use],
                                aux=a[use],limit=lim[use],y=y[use]))
            v={key:np.concatenate([u[key] for u in out]) for key in out[0]}
            idx=v['slot'].argsort()
            v={key:val[idx] for key,val in v.items()}
            assert (np.diff(v['slot'])>0).all()
            if phase=='formal':
                np.testing.assert_array_equal(v['slot'],np.arange(N))
            if modes:
                for key in ('slot','lane','limit'):
                    np.testing.assert_array_equal(v[key],modes[0][key])
                # Do not collapse unequal starting angles into identical controls.
                pos=[0,1,2,6,7,8,9,10,11,12]
                np.testing.assert_array_equal(v['start'][:,pos],modes[0]['start'][:,pos])
            modes.append(v)
        events+=modes
    assert len(q['rows'])==len(proof)
    return events,proof


def read(root,phase,letter):
    assert len(letter)==1 and letter.islower() and letter.isascii()
    bank=root/'target20'/'pool62'/'shared.pt'
    f=root/'case119mechanics'/(phase+letter+'.pt')
    h=digest(f)
    label='five-mech119'+phase+letter+'-8741'
    log=Path(label+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {label} 0')==lines.count(f'MECH_FINISH {label} {h}')==1
    assert digest(bank)==BANK
    q=torch.load(f,weights_only=True,mmap=True,map_location='cpu')
    b=torch.load(bank,weights_only=True,mmap=True,map_location='cpu')
    assert lines.count(f"MECH_SAVED {phase} {len(q['rows'])} {h}")==1
    items,c=inspect(q,b,phase)
    got=[x for x in lines if x.startswith('MECH_BATCH ')]
    assert sorted(c)==sorted(got)
    return items,dict(data=h,log=digest(log),scan=SCAN,bank=BANK,batches=len(got)),b


def describe(data,cert,phase):
    flags=[u['y'] for u in data]
    out=dict(proof=cert,phase=phase,per_test=[y.sum(0).tolist() for y in flags],
             only=[int((flags[i][:,2]^flags[i+1][:,2]).sum()) for i in (0,2)])
    out['angle_compare']=[]
    for j in (0,2):
        a,b=(v['start'][:,:6] for v in data[j:j+2])
        hit=lambda s:(np.linalg.norm(s[:,:2],axis=1)<XY)&(s[:,2]<.001)&(np.abs(s[:,3:5]).sum(1)<TILT)
        e=np.abs(a[:,3:]-b[:,3:])
        change=(e>0).any(1)
        any_force=flags[j][:,2]|flags[j+1][:,2]
        out['angle_compare'].append(dict(changed=int(change.sum()),max_abs=e.max(0).tolist(),
                   changed_goal=int((hit(a)^hit(b)).sum()),at_force=int((change&any_force).sum()),
                   max_at_force=e[any_force].max(0,initial=0).tolist()))
    if phase=='formal':
        a=np.stack(flags,axis=1)
        force=a[:,:,2]
        out['multiplicity']=np.bincount(force.sum(1),minlength=5).tolist()
        out['changes']=(force[:,:2]^force[:,2:]).sum(0).tolist()
        out['same_lane']=int((data[0]['lane']==data[2]['lane']).sum())
        out['solver']=int(a[:,:,0].any(1).sum())
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    r,mode,letter=sys.argv[1:]
    data,cert,_=read(Path(r),mode,letter)
    print(json.dumps(describe(data,cert,mode),sort_keys=True,indent=2))
