"""Audit the historical records on the original five banks. No sampling or policy calls."""
from collections import Counter
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
from case_replay import KEY,SUMMARY,digest,SEEDS,MODEL
from fixed_five import verify,TASKS
from force_start_pose import MESH,TAGS,xyz,XY,TILT
from replica_metric import check_slots

HOME=Path(__file__).resolve().parent
NATIVE='19450ce22271af460e44054c5c135921f2af38e5ebf8624c9b13966768455401'
BASE='q100stepwise100'
CODES=('ok','force','outside','speed','timeout')
FLAGS=['abnormal','assembly_contact_force','oob','success','time_out']
ORDER=('P','M','MR','D','DR','F','A')
SMALL=('v797plain100','v797stayfresh100','v797stayback100','v797deepbag100','v797backdeep100','v797holdfour100',KEY)
FULL=('h100plain100','h100stayfresh100','h100stayback100','q100deepbag100','q100backdeep100','q100holdfour100',BASE)


def classify(y,n):
    assert y.dtype==np.bool_ and y.shape==(*n.shape,5)
    assert n.dtype.kind in 'iu' and n.min()>=1 and n.max()<=375
    assert y.any(-1).all() and np.array_equal(y[...,4],n==375)
    v,f,b,ok,t=np.moveaxis(y,-1,0)
    return np.select([f,b,v,ok],[1,2,3,0],4).astype(np.int8)


def win(p):
    return (p[...,0]<np.float32(XY))&(p[...,1]<np.float32(.001))&(p[...,2]<np.float32(TILT))


def load_reviews():
    d=[]
    for name,h,arms in [('sevenScaleCheck97.json',SUMMARY,SMALL),('sevenPoint100.json',NATIVE,FULL)]:
        assert digest(HOME/name)==h
        a=json.loads((HOME/name).read_bytes())
        verify(a)
        assert set(arms)==set(a['order'][1:])
        d.append(a)
    assert d[0]['scale']==.6 and d[0]['totals'][KEY]['sha']==MODEL
    assert d[1]['at']==100000 and d[1]['totals'][BASE]['sha']==json.loads(
        (HOME/'StepwiseGrowplainS86U4000.json').read_bytes())['model']['sha']
    assert verify(d[0])==verify(d[1])
    return d


def slots_sample(cells,seed):
    # Same task sizes, same draw order as evaluate.draw. No slot pooling across banks.
    g=torch.Generator().manual_seed(seed)
    cols=[]
    for tid in range(5):
        ids=torch.where(cells%5==tid)[0]
        cols.append(ids[torch.randint(len(ids),(512,),generator=g)])
    return torch.cat(cols).numpy()


def read_record(root,row,key,slot,tag,gpu,ref=None):
    stem=row.get('files',{}).get(key,key)
    seed=row['seed']
    meta=row['models'][key]
    path=root/'fiveBanks'/str(seed)/(stem+'.json')
    assert row['logs'][key]['gpu']==gpu and digest(path)==meta['record']
    x=json.loads(path.read_bytes())
    assert x['bank']==row['bank'] and x['quick_per_task']==4096 and x['horizon_steps']==375
    assert tuple(x['info']['tags'])==TAGS and tuple(x['info']['tasks'])==TASKS
    trials=x['trials']
    assert len(trials)==8
    for i,b in enumerate(trials):
        assert b['seed']==seed+i and b['lane']==list(range(2560)) and b['flags']==FLAGS
        assert b['initial']==row['initial'][i] and b['sha']==meta['sha']
        assert b['factor']==.9 and b['excluded']==0 and b['task']==np.repeat(MESH,512).tolist()
        assert tuple(b['names'][v] for v in MESH)==TASKS
        assert np.array_equal(slot[i],b['slots']) and np.array_equal(tag[i],b['tag'])
    pose=np.stack([b['start_xy_z_tilt'] for b in trials]).astype(np.float32)
    assert pose.shape==(8,2560,3) and np.isfinite(pose).all()
    if ref is not None:
        np.testing.assert_array_equal(ref,pose)
    y=np.stack([b['outcome'] for b in trials])
    assert np.isin(y,[0,1]).all() and y.shape==(8,2560,5)
    y=y.astype(bool)
    n=np.stack([b['length'] for b in trials])
    label=classify(y,n)
    for k,test in [('by_task',label==0),('timeout',label==4),('safety',(label>0)&(label<4))]:
        assert test.reshape(8,5,512).sum((0,2)).tolist()==meta[k]
    assert (label==0).sum()==meta['success']
    return pose,y,n,label,meta['record']


def collect(root):
    panels=load_reviews()
    sz=(5,8,2560)
    frames=[]
    proof=[]
    for i,seed in enumerate(SEEDS):
        f=root/'fiveBanks'/str(seed)/'bank.pt'
        assert digest(f)==panels[0]['records'][i]['bank']
        raw=torch.load(f,weights_only=True,map_location='cpu')
        state=raw['state'].numpy()
        cells=raw['cells'].numpy()
        assert state.shape==(8192,72) and np.isfinite(state).all()
        slot=np.stack([slots_sample(raw['cells'],seed+k) for k in range(8)])
        tag=cells[slot]//5
        assert np.all(cells[slot]%5==np.arange(2560)//512)
        pos=np.stack(xyz(state,cells),1)[slot]
        roots=state[slot,59:62]
        out=((roots<np.array([0,-.675,-.05],np.float32))|(roots>np.array([1,.675,1],np.float32))).any(-1)
        ref=None
        labels=[]
        time=[]
        flags=[]
        for panel,arms,gpu in zip(panels,(SMALL,FULL),(1,(0,0,1,0,1)[i]),strict=True):
            for key in arms:
                p,y,n,a,h=read_record(root,panel['records'][i],key,slot,tag,gpu,ref)
                ref=p
                proof.append(h)
                labels.append(a)
                time.append(n)
                flags.append(y)
        frames.append(dict(slot=slot,tag=tag,p=ref,bank_pose=pos,out=out,
                           y=np.stack(flags,2),n=np.stack(time,2),a=np.stack(labels,2)))
    z={k:np.stack([r[k] for r in frames]) for k in frames[0]}
    assert z['a'].shape==sz+(14,) and len(set(proof))==70
    check_slots(z['slot'].reshape(5,8,5,512).transpose(0,2,1,3).reshape(5,5,4096).astype(np.int64))
    z['slotid']=z['slot']+np.arange(5)[:,None,None]*8192
    assert len(np.unique(z['slotid']))==37530
    assert ((z['a']==0).sum((0,1,2))==[panel['totals'][k]['success'] for panel,keys in
            zip(panels,(SMALL,FULL),strict=True) for k in keys]).all()
    return z,proof


def status(z,j):
    a=z['a']
    target=a[...,j]
    g=z['slotid']
    amount=5*8192
    available=np.bincount(g.ravel(),minlength=amount)
    wins=(a==0)
    successes=np.bincount(g[wins[...,j]],minlength=amount)
    anywins=np.bincount(g[wins.any(-1)],minlength=amount)
    samelevel=np.bincount(g[wins[...,j-6:j+1].any(-1)],minlength=amount)
    force=(a==1)&(z['n']==1)
    allforce=np.bincount(g[force.all(-1)],minlength=amount)
    first=force[...,j]
    bad=target>0
    kinds=np.select([successes[g]>0,samelevel[g]>0,anywins[g]>0],[0,1,2],3).astype(int)
    ready=win(z['p'])
    same=(a==0).any(-1)
    def group(mask):
        assert mask.shape==target.shape and not (mask&~bad).any()
        why=np.bincount(target[mask],minlength=5)
        assert why[0]==0
        unique,idx,counts=np.unique(g[mask],return_index=True,return_counts=True)
        classes=kinds[mask]
        return dict(n=int(mask.sum()),slots=len(unique),other_try_same_A=int(np.sum(classes==0)),
                    other_model_same_noise_only=int(np.sum(classes==1)),
                    opposite_noise_only=int(np.sum(classes==2)),no_success=int(np.sum(classes==3)),
                    no_success_slots=int(np.sum(classes[idx]==3)),
                    same_lane_any_win=int(same[mask].sum()),by_type=why[1:].tolist(),
                    initial_goal=int(ready[mask].sum()),end_goal=int(z['y'][...,j,3][mask].sum()),
                    first_force=int(first[mask].sum()),max_repeated=int(counts.max(initial=0)))
    repeated=bad&(allforce[g]==available[g])
    flags=z['y'][...,j,:]
    n=z['n'][...,j]
    assert np.array_equal(flags[:,:,:,:3].any(-1)|~flags[...,3],bad)
    tasks=np.broadcast_to(np.arange(2560)//512,target.shape)
    return dict(total=group(bad),by_task=[group(bad&(tasks==s)) for s in range(5)],
                by_tag=[group(bad&(z['tag']==s)) for s in range(7)],
                by_kind=[group(target==c) for c in range(1,5)],by_time=[group(bad&(n>=l)&(n<=r))
                    for l,r in [(1,1),(2,5),(6,32),(33,374),(375,375)]],
                first=group(first),all_first=group(repeated),goal=group(bad&ready),
                none=group(bad&(kinds==3)),none_later=group(bad&(kinds==3)&~first),
                any_overlap=int((flags[...,:3].sum(-1)>1).sum()),
                initial_out=int((z['out']&bad).sum()),all_initial_out=int(z['out'].sum()),
                ready=int(ready.sum()),already_first=int((ready&bad&(n==1)).sum()),
                by_all_trial_types=np.bincount(target.ravel(),minlength=5).tolist())


def report(z,proof):
    a=z['a']
    index=np.arange(2560)//512
    cross=np.zeros((5,5,5),int)
    for i in range(5):
        cross[i]=np.bincount((a[:,:,index==i,6]*5+a[:,:,index==i,13]).ravel(),minlength=25).reshape(5,5)
    small=status(z,6)
    full=status(z,13)
    assert small['total']['n']==396 and full['total']['n']==785
    assert cross.sum(0).sum(0).tolist()==full['by_all_trial_types'] and cross.sum(0).sum(1).tolist()==small['by_all_trial_types']
    for d in (small,full):
        for k in ('by_task','by_tag','by_kind','by_time'):
            assert sum(v['n'] for v in d[k])==d['total']['n']
            assert sum(v['first_force'] for v in d[k])==d['first']['n']
        assert d['none']['n']==d['total']['no_success']
        assert d['all_first']['n']<=d['none']['n'] and d['all_first']['n']<=d['first']['n']
        for v in d['by_task']+d['by_tag']+d['by_kind']+[d['total']]:
            assert v['n']==sum(v[k] for k in ('other_try_same_A','other_model_same_noise_only','opposite_noise_only','no_success'))
    return dict(source=[SUMMARY,NATIVE],records=proof,arms=[SMALL,FULL],slots=37530,trials=102400,tasks=TASKS,
                labels=CODES,tags=TAGS,scaled=small,native=full,matched=cross.tolist())


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(report(*collect(Path(sys.argv[1]))),allow_nan=False,sort_keys=True,indent=2))
