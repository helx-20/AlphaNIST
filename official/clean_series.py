"""Analyze four fixed training configurations at 85k and 86k.

Trial pairs are fixed by bank, task, repeat, lane and slot. No result selects
a policy, a sampling table or an evaluation temperature. The uncertainty
model samples initial slots, not independent training runs.
"""
from pathlib import Path
import json,sys
import numpy as np
from clean_pair import classes
from clean_release import release_ok
from clean_panel import SEEDS,TASKS,digest,parse,CERT

LABELS=('base','rows','quota','risk')
PAIRS=((1,0),(2,0),(3,0),(2,1),(3,2))
CODES=('CleanBasei','CleanRowsa','CleanRowsg','CleanBothh')
TIMES=(85000,86000)
CUTS=('first','last','average','change')
TRIALS=102400
DRAWS=5000
SEED=1328506
CRIT=102


def verify(z,arm,age):
    c=z['checkpoint']
    u=age-84000
    assert z['run']==CODES[arm]+'GrowplainS80U2000'
    assert z['updates']==u and z['steps']==u*262144 and z['screen']==CERT
    assert z['code']==('da7ef4ee1ef52d591a85690dfc4b2684e284e36d19ce16cff12a0540384be5cd' if arm==0 else '503e1ebfd3f2cd65d581aa05384f671482bb9ed528a47bcd7b1fac685b72698a' if arm==1 else '29cc2e3c5c5bec538ee36e5a7b35475e427b91e3a79472fa220009191c266b8d' if arm==2 else '88a5fce04528e098cca78ad73794ee975545cb56963eee76acf6b5712453e45e')
    assert z['parent']=='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
    assert z['bank']=='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
    assert z['score']==('0917720143cc0f25a61cf366ed0740a7f7e2622dbb51a7ed08010734f338d801' if arm==3 else '-')
    assert c['adam']==1680020+u*20 and c['iteration']==age
    assert release_ok(u,2000,c['tail']) and len(c['sha'])==64
    assert z['streams']['80']['last_lr']==c['lr']==z['streams']['81']['last_lr']
    return c['sha']


def index(raw):
    # Preserve a complete cluster of repeated evaluations whenever a slot is drawn.
    assert raw.shape==(8,2560)
    t=np.broadcast_to(np.arange(5).repeat(512),raw.shape)
    slot=np.unique(raw)
    assert len(slot)==len(np.unique(raw+8192*t))
    return [np.unique(raw[t==i],return_inverse=True)[1] for i in range(5)]


def pair(x):
    assert x.shape[-2:]==(2,4)
    y=np.stack([x[...,i]-x[...,j] for i,j in PAIRS],axis=-1)
    a,b=y[...,0,:],y[...,1,:]
    return np.stack([a,b,(a+b)*.5,b-a],axis=-1)


def aggregate(segments,draws=DRAWS,seed=SEED):
    # Trial-weighted ratios within each bank × task. All 25 strata keep equal mass.
    rng=np.random.default_rng(seed)
    boot=np.zeros((draws,8))
    point=np.zeros(8)
    slots=[]
    for ix,success in segments:
        n=np.bincount(ix)
        assert (n>0).all() and len(n)>1 and success.shape==(len(ix),2,4)
        assert np.isin(success,[0,1]).all()
        f=(1-success.astype(np.int16)).reshape(-1,8)
        counts=np.zeros((len(n),9),np.int32)
        counts[:,0]=n
        np.add.at(counts[:,1:],ix,f)
        slots.append(len(n))
        point+=f.mean(0)
        for begin in range(0,draws,100):
            chunk=min(draws-begin,100)
            r=rng.integers(0,len(n),size=(chunk,len(n)))
            tally=counts[r].sum(1,dtype=np.int64)
            boot[begin:begin+chunk]+=tally[:,1:]/tally[:,:1]
    # Convert failure counts to percentage-point improvements in success.
    fac=-100./len(segments)
    p=pair(fac*point.reshape(2,4))
    errors=pair(fac*boot.reshape(draws,2,4))-p
    se=errors.std(0,ddof=1)
    ok=se>1.e-12
    scaled=np.zeros_like(errors)
    np.divide(abs(errors),se,out=scaled,where=ok)
    critical=float(np.quantile(scaled.max((1,2)),.95,method='higher'))
    result={}
    for h,(i,j) in enumerate(PAIRS):
        for u,k in enumerate(CUTS):
            label=f'{LABELS[i]}_{LABELS[j]}_{k}'
            b=float(p[h,u])
            e=float(se[h,u])
            ci=[b-e*critical,b+e*critical] if ok[h,u] else None
            result[label]=dict(pp=b,se=e,joint=ci,
                direction='unresolved' if ci is None or ci[0]<=0<=ci[1] else 'positive' if ci[0]>0 else 'negative')
    assert len(result)==20
    return dict(items=result,critical=critical,distinct=int(sum(slots)),stratum_slots=slots,
                estimable=int(ok.sum()),repetitions=draws,seed=seed)


def cell(a,b):
    m=np.bincount(a.astype(int)*4+b.astype(int),minlength=16).reshape(4,4)
    d=m.sum(0)-m.sum(1)
    saved=int(m[1:,0].sum())
    lost=int(m[0,1:].sum())
    assert d[0]==saved-lost and d.sum()==0
    return dict(change=d.tolist(),saved=saved,lost=lost,both=int(m[1:,1:].sum()),matrix=m.tolist())


def compare(root,screen,plan):
    doc=json.loads(plan.read_bytes())
    scale=doc['scale']
    assert scale in (1.,.6) and digest(screen)==CERT
    book=json.loads(screen.read_bytes())
    files={}
    results=np.full((5,5,4096,2,4),-1,dtype=np.int8)
    groups=[]
    first=[]
    inputs=[]
    for j,at in enumerate(TIMES):
        for i,name in enumerate(LABELS):
            code=name+str(at//1000)
            spe=doc['models'][code]
            sha=verify(spe['receipt'],i,at)
            f=root/spe['folder']
            assert f.parent==root and f.name.isalnum()
            sources=[]
            for k,seed in enumerate(SEEDS[1:]):
                z,slots,out=parse(f/f'{seed}.json',book,k+1,sha,scale)
                assert z['sha']==spe['files'][k]
                if not i+j:
                    groups.extend(index(slots))
                    first.append(slots)
                    inputs.append(z['inputs'])
                assert np.array_equal(first[k],slots)
                mismatch=[u for u,(a,b) in enumerate(zip(inputs[k],z['inputs'],strict=True)) if a!=b]
                y=classes(out).reshape(8,5,512).transpose(1,0,2).reshape(5,-1)
                results[k,:,:,j,i]=y
                sources.append(dict(hash=z['sha'],node=z['node'],device=z['device'],mismatch=mismatch))
            counts=np.bincount(results[:,:,:,j,i].ravel(),minlength=4)
            assert counts.sum()==TRIALS
            files[code]=dict(checkpoint=sha,source=sources,counts=counts.tolist(),
                             threshold=bool(counts[0]>=TRIALS-CRIT),fraction=float(counts[0]/TRIALS))
    assert len({v['checkpoint'] for v in files.values()})==8
    assert len(groups)==25 and (results>=0).all()
    seg=list(zip(groups,results.reshape(25,4096,2,4)==0,strict=True))
    measures=aggregate(seg)
    assert measures['distinct']==37529
    pairs={}
    for i,j in PAIRS:
        for u,age in enumerate(TIMES):
            a=results[:,:,:,u,j]
            b=results[:,:,:,u,i]
            key=f'{LABELS[i]}_{LABELS[j]}_{CUTS[u]}'
            z=cell(a.ravel(),b.ravel())
            assert abs(z['change'][0]*100/TRIALS-measures['items'][key]['pp'])<1.e-10
            z['tasks']={name:cell(a[:,h].ravel(),b[:,h].ravel()) for h,name in enumerate(TASKS)}
            pairs[key]=z
    match=all(not t['mismatch'] for v in files.values() for t in v['source'])
    return dict(scale=scale,plan=digest(plan),screen=CERT,files=files,matched_initial=match,
                levels=['success','force','other_safety','timeout'],pairs=pairs,**measures)


if __name__=='__main__':
    print(json.dumps(compare(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
