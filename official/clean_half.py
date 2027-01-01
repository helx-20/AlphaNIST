"""Supplement: same W113 warm start and both branches, inference std fixed at half."""
from pathlib import Path
import json, sys
import numpy as np
from clean_panel import parse, CERT, SEEDS, TASKS, digest
from clean_series import index, cell
from clean_more import HIGH, TYPES, check
from clean_pair import classes
from clean_leaders import RUNS
from quiet_scale import KEY, ORIGINAL, stamp, endpoint, FACTORS
from probe_stats import intervals
from pick_end_compare import draw_by_task


SEED=135002
NAMES,_,AGES,_=TYPES['w']
PAIRS=('usual_start','balanced_start','balanced_usual')
CUTS=('first','last','average')


def summarize(data,slots,reps=5000):
    assert data.shape==(*slots.shape,5) and np.isin(data,[0,1,2,3]).all()
    a,b,c,d,e=(data==0).astype(np.int8).transpose(3,0,1,2)
    # The two direct differences keep the covariance through the same start.
    gaps=np.stack((b-a,c-a,d-a,e-a,d-b,e-c),axis=-1)
    assert np.array_equal(gaps[...,2:4]-gaps[...,:2],gaps[...,4:])
    keys=tuple(k+'_'+s for k in PAIRS for s in CUTS)
    def pack(q):
        v=q.reshape(-1,3,2)
        v=np.concatenate((v,v.mean(2,keepdims=True)),axis=-1)
        return dict(zip(keys,v.reshape(-1,9).T,strict=True))
    means={k:float(v[0]) for k,v in pack(gaps.mean((0,1,2))*100).items()}
    boot=pack(draw_by_task(gaps,slots,reps,SEED).mean(0))
    ci=intervals(means,boot,keys)
    assert ci['family']==9
    paired={}
    for k,(i,j) in enumerate(((0,1),(0,2),(0,3),(0,4),(1,3),(2,4))):
        key=PAIRS[k//2]+'_'+CUTS[k%2]
        left,right=data[...,i],data[...,j]
        x=cell(left.ravel(),right.ravel())
        x['by_task']={t:cell(left[:,h].ravel(),right[:,h].ravel()) for h,t in enumerate(TASKS)}
        x['by_bank']=gaps[...,k].sum((1,2)).tolist()
        assert sum(v['change'][0] for v in x['by_task'].values())==sum(x['by_bank'])==x['change'][0]
        assert abs(x['change'][0]*100/slots.size-means[key])<1.e-11
        paired[key]=x
    return dict(**ci,pairs=paired,seed=SEED,draws=reps)


def measure(root,plan):
    from quiet_scale import load, STD, identical
    doc=json.loads(plan.read_bytes())
    org=RUNS[1]
    assert KEY==org['old'] and org['sha']==HIGH['w'][2]==ORIGINAL
    assert doc['scale']==.5 and doc['part']=='w' and len(doc['models'])==4
    assert digest(root/org['model'])==ORIGINAL
    f=root/'screen130/v1/screen130.json'
    assert digest(f)==CERT
    cert=json.loads(f.read_bytes())
    key='quietfive113'
    old=load(endpoint(root,key))
    assert old['diagnostic']==stamp(key) and FACTORS[key]==.5
    weights=load(root/org['model'])['actor_state_dict']
    weights[STD].mul_(.5)
    assert weights.keys()==old['actor_state_dict'].keys()
    assert all(identical(v,old['actor_state_dict'][k]) for k,v in weights.items())
    runs={}
    slots=[]
    x=np.empty((5,5,4096,5),dtype=np.int8)
    inputs=[]
    def ingest(name,folder,actor,pins):
        assert name not in runs and folder.isalnum() and len(pins)==5
        files=[]
        ix=len(runs)
        for k,s in enumerate(SEEDS[1:]):
            r,a,y=parse(root/'clean132'/folder/(str(s)+'.json'),cert,k+1,actor,.5)
            assert r['sha']==pins[k]
            if not ix:
                assert r['node']=='original' and int(r['device'][1])==[0,0,1,0,1][k]
                slots.append(index(a))
                inputs.append((a,r['inputs']))
            assert np.array_equal(a,inputs[k][0])
            diff=[i for i,(u,v) in enumerate(zip(inputs[k][1],r['inputs'],strict=True)) if u!=v]
            files.append(dict(seed=s,hash=r['sha'],node=r['node'],device=r['device'],mismatch=diff))
            x[k,:,:,ix]=classes(y).reshape(8,5,512).transpose(1,0,2).reshape(5,4096)
        n=np.bincount(x[...,ix].ravel(),minlength=4)
        assert n.sum()==102400
        runs[name]=dict(actor=actor,folder=folder,files=files,counts=n.tolist(),pass_target=bool(n[0]>=102298))
    ingest('w113','oldw113h',ORIGINAL,doc['start'])
    for n in NAMES:
        first,last=[doc['models'][n+str(t)] for t in AGES]
        assert first['final']==last['final']
        for age,z in zip(AGES,(first,last),strict=True):
            ingest(n+str(age),z['folder'],check('w',n,age,z),z['files'])
    assert len(set(r['actor'] for r in runs.values()))==5
    total=sum(len(np.unique(v)) for bank in slots for v in bank)
    assert total==37529
    return dict(plan=digest(plan),screen=CERT,scale=.5,trials=102400,slots=total,runs=runs,
                matched_initial=all(not f['mismatch'] for r in runs.values() for f in r['files']),
                labels=['success','force','other_safety','timeout'],**summarize(x,np.array(slots)))


if __name__=='__main__':
    print(json.dumps(measure(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))
