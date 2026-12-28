"""Four measured policies per age, all evaluated on the same five banks and lanes."""
import sys,json
from pathlib import Path
import torch
import numpy as np
import aim_reduced_source as src
import aim_noise_source as full
from aim_noise_stats import draw_by_task,SEED
from aim_teacher import record
from probe_stats import intervals
from five_banks import BANKS
from fixed_five import STAMP,TASKS,verify
from five_development import audit,five_log,summary
from global_suite import batch
from replica_metric import check_slots
from state_risk import digest,load

PART='ce70c314c48014dcabe2ec16d0752b79cef0700fb16af507d577d1aeb0e069d1'
NAMES=('N','S','S_N','U','V')
AGES=src.AGES
ORDER=tuple((name,a) for a in AGES for name in ('P','JP','P6','J6'))


def effects(counts):
    assert counts.shape[-1]==len(ORDER)
    x=np.asarray(counts,dtype=float)
    p,j,q,v=(x[...,i::4] for i in range(4))
    n=j-p
    s=v-q
    shift_p=q-p
    shift_j=v-j
    np.testing.assert_allclose(s-n,shift_j-shift_p,rtol=0,atol=1.e-11)
    return dict(zip(NAMES,(n,s,s-n,shift_p,shift_j),strict=True))


def reductions(table):
    """Retain every change between success, safety and timeout under the smaller noise."""
    x=np.asarray(table)
    assert x.shape==(4,5,3,3) and x.dtype.kind in 'ui' and x.min()>=0
    lost=x[:,:,0,1:].sum((1,2))
    saved=x[:,:,1:,0].sum((1,2))
    return dict(saved=saved.tolist(),lost=lost.tolist(),net=(saved-lost).tolist())


def estimate(y,slots,reps=5000):
    assert y.shape==slots.shape+(16,) and y.shape[:2]==(5,5)
    assert y.dtype.kind in 'iu' and np.isin(y,[0,1,2]).all()
    for row in y:
        effects(row==0)
    counts=np.stack([(y==j).sum((0,2)) for j in range(3)])
    assert counts.shape==(3,5,16) and (counts.sum(0)==slots.size//5).all()
    transition=[]
    for i in range(2,16,4):
        code=3*y[...,i]+y[...,i+1]
        transition.append([np.bincount(row.ravel(),minlength=9).reshape(3,3)
                           for row in code.swapaxes(0,1)])
    change=reductions(transition)
    np.testing.assert_array_equal(np.asarray(transition).sum(3),counts[:,:,2::4].transpose(2,1,0))
    np.testing.assert_array_equal(np.asarray(transition).sum(2),counts[:,:,3::4].transpose(2,1,0))
    raw=effects(counts[0].sum(0))
    np.testing.assert_array_equal(change['net'],raw['S'])
    points={k:v.mean()*100./slots.size for k,v in raw.items()}
    draws=effects(draw_by_task(y==0,slots,reps).mean(0))
    stats=intervals(points,{k:v.mean(-1) for k,v in draws.items()},NAMES)
    assert stats['family']==5 and all(z['direction']!='undefined' for z in stats['items'].values())
    return dict(ages=AGES,order=ORDER,seed=SEED,reps=reps,counts=counts.tolist(),stats=stats,
                transition=np.asarray(transition).tolist(),change=change)


def archive(f,files):
    f=Path(f)
    h=digest(f)
    assert digest(src.HERE/f.name)==h and f.name not in files
    files[f.name]=h
    return json.loads(f.read_bytes())


def review(root):
    old=src.old_panel()
    files={src.CONTROL.name:src.PIN,'AIM_REDUCED_CN.md':src.PLAN,'AIM_NOISE_CN.md':full.PLAN}
    base=archive('aimReducedControls93.json',files)
    assert files['aimReducedControls93.json']==PART and base==src.original(root,old)
    rows={}
    refs={}
    for a in AGES:
        stage='x'+str(a)
        p=src.naming('p',a)[1]
        jp='m93jp'+str(a)
        p6=src.BASES[a][0]
        j6='c93j'+str(a)
        ref=archive(f'aimNoiseCheck93{stage}.json',files)
        verify(ref)
        panel=archive(full.metadata(stage),files)
        assert panel==full.build(root,stage,False)
        extra=archive(src.metadata(a),files)
        assert extra==src.build(root,a,False)
        assert ref['stages']==[stage] and panel['inputs']==extra['inputs']
        pp,r=src.native(root,'p',a)
        pp6,sha,token,_,scale=src.parent(root,a,old)
        assert scale.tolist()==extra['probe'][j6]['donated']==base[p6]['sigma']
        assert panel['models'][jp]['source']==extra['models'][j6]['source']==ref['training'][src.naming('j',a)[1]]['sha']
        assert panel['models'][jp]['noise']==ref['training'][p]['sha']==r['sha']
        assert panel['probe'][jp]['donated']==load(pp)['actor_state_dict'][src.STD].tolist()
        rows[p]=(pp,r['sha'],r['log'])
        rows[jp]=(full.endpoint(root,jp),panel['models'][jp]['sha'],files[full.metadata(stage).name])
        rows[p6]=(pp6,sha,token)
        rows[j6]=(src.endpoint(root,j6),extra['models'][j6]['sha'],files[src.metadata(a).name])
        refs.update({p:ref,jp:ref,p6:old})
    names=list(rows)
    assert len(names)==len({row[1] for row in rows.values()})==16
    actors={k:(k,v[0]) for k,v in rows.items()}
    records,slots,outcomes=[],[],[]
    for i,(s,h) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert digest(folder/'bank.pt')==h and s==src.SEEDS[i]
        rec,_,ids=audit(folder,s,actors)
        keys=None
        logs={}
        ys=[]
        for n,(path,sha,token) in rows.items():
            y=rec['models'][n]
            assert y['sha']==sha
            logs[n]=five_log('original',n,s,y,path,token,folder)
            assert logs[n]['gpu']==src.CARDS[i]
            if n in refs:
                prev=refs[n]['records'][i]
                assert y==prev['models'][n] and logs[n]==prev['logs'][n]
                assert all(rec[t]==prev[t] for t in ('seed','bank','initial','slots'))
            v,keys=record(root,rec,n,keys)
            ys.append(v)
        np.testing.assert_array_equal(batch([r['slots'] for r in keys]),ids)
        slots.append(ids)
        outcomes.append(np.stack(ys,-1))
        records.append(dict(**rec,logs=logs))
    slots=np.stack(slots)
    check_slots(slots)
    totals=summary(records,names)
    assert all(totals[k]==v['totals'][k] for k,v in refs.items())
    panel=dict(records=records,manifest=STAMP,slots=37530,trials=102400,order=names,totals=totals,tasks=list(TASKS))
    verify(panel)
    analysis=estimate(np.stack(outcomes),slots)
    for i,k in enumerate(('by_task','safety','timeout')):
        assert np.asarray(analysis['counts'][i]).T.tolist()==[totals[n][k] for n in names]
    return dict(**panel,files=files,analysis=analysis)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(review(Path(sys.argv[1])),indent=2,allow_nan=False))
