"""Nine comparisons of the double-pool near-uniform arm at full and half noise, per scale."""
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


from clean_release import release_ok
from clean_extend import BANK
from clean_more import hex64

EVEN='0a41d99423ef727787f742e8593e861abc10369cf0c4ad76f4111576fb06afaf'


def even_check(label,age,z):
    if label!='weven':
        return check('w',label,age,z)
    assert age in (114000,115000) and z['manifest']==EVEN
    part=z['receipt']
    final=z['final']
    assert hex64(final['sha_launch']) and part['sha_launch']==final['sha_launch']
    for a,k in ((part,age-113000),(final,2000)):
        assert a['code']==EVEN and a['method']=='rows' and a['score']=='-'
        assert a['run']=='CleanRowsgduGrowplainS96U2000' and a['parent']==ORIGINAL
        assert a['bank']==BANK and a['screen']==CERT
        assert set(a['streams'])=={'96','97','98','99'}
        assert a['updates']==k and a['steps']==k*524288
        if a is part:
            assert a['leg']==2000
        else:
            assert set(a['streams'])==set(a['seeds'])
            assert all(not w['mask_hits'] for w in a['seeds'].values())
        ck=a['checkpoint']
        assert ck['iteration']==113000+k and ck['adam']==20*(113001+k)
        assert ck['sha']!=ORIGINAL and hex64(ck['sha']) and release_ok(k,2000,ck['tail'])
        assert all(w['last_lr']==ck['lr'] for w in a['streams'].values())
    ck=part['checkpoint']
    assert (ck['sha']==final['checkpoint']['sha'])==(age==115000)
    if age==115000:
        assert ck==final['checkpoint'] and part['streams']==final['streams']
    c=final['conditional']
    assert c['ranks']==4 and c['rollout_rows']==524288 and c['batch_rows']==65536
    assert c['uses']==[0,524288000,524288000]+[0]*17
    assert c['updates']==2000 and c['error_max']<=2.e-7 and 0<=c['upper'][3]<1.e-17
    return ck['sha']


SEED=135003
NAMES,_,AGES,_=TYPES['w']
NAMES=(*NAMES,'weven')
PAIRS=('even_start','even_usual','even_balanced')
CUTS=('first','last','average')


def summarize(data,slots,reps=5000):
    assert data.shape==(*slots.shape,7) and np.isin(data,[0,1,2,3]).all()
    a,b,c,d,e,f,g=(data==0).astype(np.int8).transpose(3,0,1,2)
    # The two direct differences keep the covariance through the same start.
    gaps=np.stack((f-a,g-a,f-b,g-c,f-d,g-e),axis=-1)
    assert np.array_equal(gaps[...,:2]-gaps[...,2:4],np.stack((b-a,c-a),axis=-1))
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
    for k,(i,j) in enumerate(((0,5),(0,6),(1,5),(2,6),(3,5),(4,6))):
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
    scale=doc['scale']
    assert scale in (1.,.5) and doc['part']=='w' and len(doc['models'])==6
    assert digest(root/org['model'])==ORIGINAL
    f=root/'screen130/v1/screen130.json'
    assert digest(f)==CERT
    cert=json.loads(f.read_bytes())
    if scale==.5:
        key='quietfive113'
        old=load(endpoint(root,key))
        assert old['diagnostic']==stamp(key) and FACTORS[key]==.5
        weights=load(root/org['model'])['actor_state_dict']
        weights[STD].mul_(.5)
        assert weights.keys()==old['actor_state_dict'].keys()
        assert all(identical(v,old['actor_state_dict'][k]) for k,v in weights.items())
    runs={}
    slots=[]
    x=np.empty((5,5,4096,7),dtype=np.int8)
    inputs=[]
    def ingest(name,folder,actor,pins):
        assert name not in runs and folder.isalnum() and len(pins)==5
        files=[]
        ix=len(runs)
        for k,s in enumerate(SEEDS[1:]):
            r,a,y=parse(root/'clean132'/folder/(str(s)+'.json'),cert,k+1,actor,scale)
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
    ingest('w113','oldw113h' if scale==.5 else 'oldn113',ORIGINAL,doc['start'])
    for n in NAMES:
        first,last=[doc['models'][n+str(t)] for t in AGES]
        assert first['final']==last['final']
        for age,z in zip(AGES,(first,last),strict=True):
            ingest(n+str(age),z['folder'],even_check(n,age,z),z['files'])
    assert len(set(r['actor'] for r in runs.values()))==7
    total=sum(len(np.unique(v)) for bank in slots for v in bank)
    assert total==37529
    return dict(plan=digest(plan),screen=CERT,scale=scale,trials=102400,slots=total,runs=runs,
                matched_initial=all(not f['mismatch'] for r in runs.values() for f in r['files']),
                labels=['success','force','other_safety','timeout'],**summarize(x,np.array(slots)))


if __name__=='__main__':
    print(json.dumps(measure(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))
