"""Separate replication when a seed does not recreate historical rollouts bit for bit."""
from pathlib import Path
import json,sys
import numpy as np
from pose_check import SEEDS,BOARDS,inspect,digest,TASKS
from pose_replay import KEY
from pose_features import DEPTH,describe,compare,report,summary,Y,ALIGN,TAGS


def labels(y):
    abnormal,force,oob,success,timeout=y.T
    assert not abnormal.any() and not (force&oob).any() and y.any(1).all()
    return np.select([force,oob,success],[1,2,0],default=3)


def transition(old,new,exact,clock):
    m=np.bincount(4*old+new,minlength=16).reshape(4,4)
    all_force=old==1
    same=(old==new)&all_force
    assert np.all(old[exact]==new[exact])
    def group(keep):
        out=[int(np.count_nonzero(keep&x)) for x in
             [exact,same&~exact,new>=2,new==0]]
        assert sum(out)==int(keep.sum())
        return out
    return dict(matrix=m.tolist(),original_force=group(all_force),first=group(all_force&(clock==1)),
                later=group(all_force&(clock>1)),added=int(m[:,1].sum()-m[1,1]))


def run(root):
    f=Path('poseCheck104.json')
    audit=json.loads(f.read_bytes())
    groups={}
    gaps=[]
    codes=[]
    for seed,g,proof in zip(SEEDS,BOARDS,audit['records'],strict=True):
        info,batches=inspect(root,seed,g,True)
        assert info==proof
        original=root/'fiveBanks'/str(seed)/(KEY+'.json')
        assert digest(original)==proof['original']
        prior=json.loads(original.read_bytes())['trials']
        for (r,p,h,exact),b in zip(batches,prior,strict=True):
            starts=np.array(r['start_xy_z_tilt'],np.float32)
            offsets=np.r_[0,np.cumsum(r['length'])]
            assert starts.shape==(2560,3) and np.isfinite(starts).all()
            flags=np.array(r['outcome'],bool)
            old=labels(np.array(b['outcome'],bool))
            new=labels(flags)
            codes.append(np.stack([old,new,exact,b['length']],1))
            m=np.linalg.norm(h[:,8:11].astype(float),axis=1)*1000
            gaps.extend(np.maximum.reduceat(m,offsets[:-1])[new==0].tolist())
            for i,k in enumerate(new):
                start,end=offsets[i:i+2]
                task=i//512
                slot=r['slots'][i]
                key=(seed,task,slot)
                assert 0<=slot<8192 and 0<=task<5
                z=np.vstack((starts[i],p[start:end]))
                rec=groups.setdefault(key,dict(good=[],bad=[]))
                if k==0:
                    rec['good'].append(z)
                else:
                    row=describe(z,DEPTH[task],h[start:end],flags[i])
                    assert row['kind']==k
                    row.update(task=task,tag=r['tag'][i],exact=bool(exact[i]),old=int(old[i]))
                    rec['bad'].append(row)
    hist,new,exact,clock=np.concatenate(codes).T
    exact=exact.astype(bool)
    assert len(groups)==37530 and len(hist)==102400 and np.bincount(hist).tolist()==[101952,339,56,53]
    assert int((~exact).sum())==audit['totals']['different']
    assert int((~exact&(hist>0)).sum())==audit['totals']['different_fail']
    delta=transition(hist,new,exact,clock)
    assert sum(delta['first'])==33
    rows=[]
    for rec in groups.values():
        for v in rec['bad']:
            succ=rec['good']
            v['others']=len(succ)+len(rec['bad'])-1
            v['sibling']=len(succ)
            for mm in [.5,1,2]:
                v['cmp'+str(mm)]=compare(v,succ,mm*.001)
            rows.append(v)
    assert len(rows)+len(gaps)==102400
    result=report(rows,gaps)
    assert np.bincount(new).tolist()==[len(gaps)]+[result[name]['total']['n'] for name in Y[1:]]
    force=[v for v in rows if v['kind']==1]
    groups={lab:summary([v for v in force if test(v)]) for lab,test in (
        ('repeated',lambda v:v['exact']),('repeated_later',lambda v:v['exact'] and v['t']>1),
        ('different',lambda v:not v['exact']),('added',lambda v:v['old']!=1))}
    assert groups['repeated']['n']==delta['original_force'][0]
    assert groups['repeated_later']['n']==delta['later'][0] and groups['added']['n']==delta['added']
    return dict(source=digest(f),mode='separate_replay',transition=delta,
                overlap=groups,tasks=TASKS,align=ALIGN,tags=TAGS,**result)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
