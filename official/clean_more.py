"""Predeclared supplements to clean_series. Pair masks and original receipts are mandatory."""
from pathlib import Path
import json,sys,re
import numpy as np
from clean_pair import classes
from clean_release import release_ok
from clean_panel import SEEDS,TASKS,digest,parse,CERT
from clean_series import verify,index,cell,TRIALS,CRIT,DRAWS,SEED,LABELS,PAIRS,CUTS
from clean_extend import ORIGIN,BANK,parent,PROGRAM

GLOBAL=('base','quota','single','double')
EDGES=((2,0),(2,1),(3,0),(3,1),(3,2))
RECIPES=('3a4d8d045deeee4dbd9d96e97e9c4c6d24928571180877f17628ade60e9e1a64','945ffbe1a2f774af8d4ee155b7adc46c5d916c39eb9b28b5ba3f97c0c42edec2')
TYPES={'whole':(GLOBAL,EDGES,(85000,86000),CUTS),'follow':(LABELS,PAIRS,(86500,),('follow',))}

HIGH={
    'f':(92000,84,'bf8e59b874a296db42d0d5fe58ce23b8156eb13caf738e09bd864475f988ff5c',('by','gsy'),
         ('dfe17062b46b180132e7f249b128979174b7e293824946a1b065b4523ffee02c','0d6e080a6a19b1ce7c1c4674814292eea17a47d3b8381e3553357ae4b98458c7'),0.5),
    'w':(113000,96,'f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5',('bx','gsx'),
         ('9c7d0ea73b5f274081fd42bf9e88c879850494ba1a308e5e43fcf47485dc8221','b5efd4491cd44087161427070ba25692c6a0442c14c920a9699d0588647b0984'),0.6)
}
for h,(start,_,_,_,_,_) in HIGH.items():
    TYPES[h]=((h+'plain',h+'prefix'),((1,0),),(start+1000,start+2000),CUTS)


def hex64(v):
    return isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v)


def check(part,name,at,obj):
    labels,_,ages,_=TYPES[part]
    assert at in ages
    i=labels.index(name)
    s=obj['receipt']
    if part=='whole' and i<2:
        return verify(s,2*i,at)
    ck=s['checkpoint']
    if part=='whole':
        ver=('gsb','gdb')[i-2]
        assert s['code']==RECIPES[i-2]
        assert s['run']=='CleanRows'+ver+'GrowplainS80U2000'
        assert s['method']=='rows' and s['score']=='-' and s['parent']==ORIGIN
        n=at-84000
        seeds=(80,81) if i==2 else (80,81,82,83)
        assert s['sha_launch']==obj['final']['sha_launch'] and s['code']==obj['final']['code']
        z=obj['final']
        assert z['run']==s['run'] and z['updates']==2000 and z['screen']==CERT
        assert z['bank']==BANK and z['parent']==ORIGIN and z['score']=='-'
        assert z['steps']==len(seeds)*131072*2000 and z['checkpoint']['iteration']==86000
        assert z['checkpoint']['adam']==1720020 and z['conditional']['ranks']==len(seeds)
        assert z['conditional']['batch_rows']==65536
        assert (z['checkpoint']['sha']==ck['sha'])==(at==86000)
    elif part in HIGH:
        start,seed,actor,variants,recipes,_=HIGH[part]
        method=('base','rows')[i]
        run=f'Clean{method.capitalize()}{variants[i]}GrowplainS{seed}U2000'
        seeds=(seed,seed+1)
        n=at-start
        z=obj['final']
        assert obj['manifest']==recipes[i] and s['sha_launch']==z['sha_launch']
        for record,updates in ((s,n),(z,2000)):
            assert record['code']==recipes[i] and record['run']==run and record['parent']==actor
            assert record['method']==method and record['score']=='-'
            assert record['updates']==updates and record['steps']==262144*updates
            assert record['bank']==BANK and record['screen']==CERT
            assert set(record['streams'])==set(map(str,seeds))
            # Interim reader: log and checkpoint only. Final reader: the entire sampler ledger.
            if record is z or 'seeds' in record:
                assert set(record['seeds'])==set(map(str,seeds))
                assert all(not v['mask_hits'] for v in record['seeds'].values())
            else:
                assert record['leg']==2000
            assert all(v['last_lr']==record['checkpoint']['lr'] for v in record['streams'].values())
        assert release_ok(2000,2000,z['checkpoint']['tail'])
        if n==2000:
            assert ck==z['checkpoint'] and s['streams']==z['streams']
        assert z['checkpoint']['iteration']==start+2000 and z['checkpoint']['adam']==20*(start+2001)
        assert hex64(z['checkpoint']['sha']) and z['checkpoint']['sha']!=actor
        assert (ck['sha']==z['checkpoint']['sha'])==(n==2000)
        if i:
            assert z['conditional']['ranks']==2 and z['conditional']['batch_rows']==65536
    else:
        ver=tuple(PROGRAM)[i]
        v,m=PROGRAM[ver]
        pre=obj['final']
        assert parent(ver,pre)[0]==s['parent']
        assert s['run']=='Clean'+m.capitalize()+ver+'GrowplainS82U500'
        assert s['method']==m and s['score']==pre['score']
        assert ('twenty' in s)==(v in ('g','h'))
        assert hex64(obj['manifest']) and s['code']==obj['manifest']
        n=500
        seeds=(82,83)
        assert all(not s['seeds'][str(k)]['mask_hits'] for k in seeds)
    assert s['screen']==CERT and s['bank']==BANK and hex64(s['sha_launch'])
    assert s['updates']==n and s['steps']==n*len(seeds)*131072
    assert set(s['streams'])==set(map(str,seeds))
    assert all(r['last_lr']==ck['lr'] for r in s['streams'].values())
    assert ck['iteration']==at and ck['adam']==20*(at+1)
    assert hex64(ck['sha']) and ck['sha']!=s['parent'] and release_ok(n,500 if part=='follow' else 2000,ck['tail'])
    return ck['sha']


def summarize(part,segments,draws=DRAWS,seed=SEED):
    names,edges,ages,cuts=TYPES[part]
    def effects(x):
        z=x.reshape(*x.shape[:-1],len(ages),len(names))
        gain=np.stack([z[...,i]-z[...,j] for i,j in edges],-2)
        if len(ages)==1:return gain
        a,b=gain[...,0],gain[...,1]
        return np.stack([a,b,(a+b)/2,b-a],-1)
    rng=np.random.default_rng(seed)
    m=len(ages)*len(names)
    raw=np.zeros((draws+1,m))
    slots=[]
    for ids,success in segments:
        assert success.shape==(len(ids),len(ages),len(names)) and np.isin(success,[0,1]).all()
        n=np.bincount(ids)
        assert len(n)>1 and min(n)>0
        slots.append(len(n))
        count=np.zeros((len(n),m+1),dtype=np.int32)
        count[:,0]=n
        np.add.at(count[:,1:],ids,(success.reshape(-1,m)==0).astype(np.int32))
        raw[0]+=count[:,1:].sum(0)/n.sum()
        for start in range(1,draws+1,100):
            stop=min(start+100,draws+1)
            pos=rng.integers(0,len(n),size=(stop-start,len(n)))
            v=count[pos].sum(1,dtype=np.int64)
            raw[start:stop]+=v[:,1:]/v[:,:1]
    f=effects(raw*(-100./len(slots)))
    std=f[1:].std(0,ddof=1)
    valid=std>1e-12
    z=np.zeros_like(f[1:])
    np.divide(abs(f[1:]-f[0]),std,out=z,where=valid)
    crit=float(np.quantile(z.max((1,2)),.95,method='higher'))
    out={}
    for k,(i,j) in enumerate(edges):
        for h,c in enumerate(cuts):
            p=float(f[0,k,h])
            se=float(std[k,h])
            ci=[p-crit*se,p+crit*se] if valid[k,h] else None
            out[f'{names[i]}_{names[j]}_{c}']=dict(pp=p,se=se,joint=ci,
                direction='unresolved' if ci is None or ci[0]<=0<=ci[1] else 'positive' if ci[0]>0 else 'negative')
    assert len(out)==len(cuts)*len(edges)
    return dict(items=out,critical=crit,distinct=int(sum(slots)),stratum_slots=slots,
                estimable=int(valid.sum()),repetitions=draws,seed=seed)


def compare(root,screen,plan):
    doc=json.loads(plan.read_bytes())
    part=doc['part']
    names,edges,ages,cuts=TYPES[part]
    scale=doc['scale']
    assert digest(screen)==CERT and scale in (1.,HIGH[part][-1] if part in HIGH else .6)
    book=json.loads(screen.read_bytes())
    data=np.full((25,4096,len(ages),len(names)),-1,dtype=np.int8)
    groups=[]
    inputs=[]
    files={}
    for j,at in enumerate(ages):
        for i,name in enumerate(names):
            code=name+str(at)
            spe=doc['models'][code]
            sha=check(part,name,at,spe)
            folder=root/spe['folder']
            assert folder.parent==root and folder.name.isalnum() and len(spe['files'])==5
            records=[]
            for k,seed in enumerate(SEEDS[1:]):
                r,idx,y=parse(folder/f'{seed}.json',book,k+1,sha,scale)
                assert r['sha']==spe['files'][k]
                if i+j==0:
                    groups.extend(index(idx))
                    inputs.append((idx,r['inputs']))
                assert np.array_equal(idx,inputs[k][0])
                mis=[q for q,(a,b) in enumerate(zip(inputs[k][1],r['inputs'],strict=True)) if a!=b]
                f=classes(y).reshape(8,5,512).transpose(1,0,2).reshape(5,4096)
                data[5*k:5*k+5,:,j,i]=f
                records.append(dict(hash=r['sha'],node=r['node'],device=r['device'],mismatch=mis))
            counts=np.bincount(data[:,:,j,i].ravel(),minlength=4)
            files[code]=dict(checkpoint=sha,source=records,counts=counts.tolist(),
                        threshold=bool(counts[0]>=TRIALS-CRIT),fraction=float(counts[0]/TRIALS))
    if part in HIGH:
        for name in names:
            a,b=(doc['models'][name+str(j)] for j in ages)
            assert a['final']==b['final']
    assert len(files)==len(doc['models'])==len({v['checkpoint'] for v in files.values()})
    assert len(groups)==25 and (data>=0).all()
    out=summarize(part,list(zip(groups,data==0,strict=True)))
    assert out['distinct']==37529
    pairs={}
    for i,j in edges:
        for u in range(len(ages)):
            a,b=data[:,:,u,j],data[:,:,u,i]
            z=cell(a.ravel(),b.ravel())
            key=f'{names[i]}_{names[j]}_{cuts[u]}'
            assert abs(z['change'][0]*100/TRIALS-out['items'][key]['pp'])<1e-10
            z['tasks']={t:cell(a[k::5].ravel(),b[k::5].ravel()) for k,t in enumerate(TASKS)}
            pairs[key]=z
    return dict(part=part,scale=scale,plan=digest(plan),screen=CERT,files=files,
                matched_initial=all(not r['mismatch'] for v in files.values() for r in v['source']),
                levels=['success','force','other_safety','timeout'],pairs=pairs,**out)


if __name__=='__main__':
    print(json.dumps(compare(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
