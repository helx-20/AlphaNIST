"""Recheck paired reset slots, widths, allocation, saved labels and card chronology."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from freeze_report import POLICY,NETS,LAW,RISK,D,sha
from whole_stats import ARMS,analyze,raw_trace
from whole_gradient import CANDIDATE,CONTROL

PIN='a4759cb4001e5111f85441d9e6bac42a7587f6950e1b5610dd1e2a97b338b302'
FIT='5406e5f6c51e495ad84f4f2f44bd293fb864b4ebdfaddc02a57ede61c95bf605'
CENTER='9c55b6ca729859b10dc0597165796f34fd5cbe1611cee9216b5f6c353f2103be'
CODE='733aa1f'
TAG='fz16'
PREFIX='data/target20/search/SearchGrowplainS74U36'
INDEX={'pilot':(6200,2),'first':(6000,64),'second':(6064,64)}


def verify_rank(rule,z,counts,t):
    age,w,l,p,y,pred,task=(z[k].numpy() for k in ('age','weight','lineage','prob','score','prediction','task'))
    assert z['t']==t and age.shape==p.shape==w.shape==l.shape==task.shape==y.shape==(4096,)
    assert pred.shape==(4096,2) and np.isfinite(pred).all()
    assert 0<=age.min()<=age.max()<350 and task.min()>=0 and task.max()<5
    assert w.min()>0 and w.max()<2.097 and np.isin(l,(.5,1.)).all()
    assert 0<=p.min()<=p.max()<=1 and pred[:,1].min()>=1.-1.e-8
    assert rule in (*ARMS,'price')
    if rule in ('head','price'):
        gain=pred[:,0]
        assert gain.min()>0
    else:
        gain=p*(1.-p)
        np.testing.assert_allclose(gain,pred[:,0],rtol=1.e-12,atol=1.e-15)
    val=gain*w.astype(float)**2
    if rule=='price':
        val=np.maximum(0.,val-89.64052278119091*pred[:,1])
    elif rule!='weighted':
        val/=np.maximum(8.,pred[:,1])
    np.testing.assert_allclose(val,y,atol=1.e-12,rtol=1.e-10)
    src,dst,choice=(z[k].numpy() for k in ('src','dst','choice'))
    eligible=np.where((age>=32)&(age<=128)&(l==1))[0]
    vacant=np.where(age==0)[0]
    positive=np.count_nonzero(val[eligible]>0) if rule=='price' else len(eligible)
    wish=min(20,positive)
    n=min(wish,len(vacant)//2)
    assert counts==[t+352,len(eligible),len(vacant),wish,n]
    if rule=='price':
        assert (val[src]>0.).all()
    assert src.shape==dst.shape==choice.shape==(n,) and len(np.unique(choice))==n
    assert np.all((choice>=0)&(choice<len(vacant))) and np.all(l[vacant]==1)
    np.testing.assert_array_equal(vacant[choice],dst)
    order=val if rule=='price' else y
    np.testing.assert_array_equal(eligible[np.argsort(-order[eligible],kind='stable')[:n]],src)
    return np.bincount(task[src].astype(int),minlength=5)


def block(r,rows,m,i,j):
    assert r['arm']==('control' if m=='control' else 'fresh') and r['rule']==m
    assert r['index']==i and r['rank']==j and r['seed']==7700000+20*i+j and r['warm']==352
    assert (r['actor'],r['table'],r['risk'],r['nets'],r['fit'],r['center'])==(POLICY,LAW,RISK,NETS,FIT,CENTER)
    assert len(r['ages'])==351 and r['ages'][-1]==0 and min(r['ages'])>=0 and sum(r['ages'])==4096
    assert len(r['incoming'])==4 and min(r['incoming'])>=0 and sum(r['incoming'])==4096
    assert r['incoming'][0]==r['incoming'][3]==0
    fault,n,ok,safety=r['totals']
    assert fault==0 and n>=ok+safety and min(ok,safety)>=0 and r['replay_max']==0.
    assert 0<r['mass']<4096*32*2.8 and r['drawn']>4096
    draws=np.array(r['starts'],int)
    assert draws.shape==(384,2) and (draws[0]==4096).all() and (draws>=0).all()
    assert int(draws[:,0].sum())+r['unused_final']==r['drawn']
    assert int(draws[353:,0].sum())+r['unused_final']==n
    assert (draws[:,0]>=draws[:,1]).all() and sum(draws[:,0]-draws[:,1])==r['forks']==r['copies']
    a=r['audit']
    assert len(a['occupied'])==32 and min(a['occupied'])>=0 and max(a['occupied'])<=4096
    assert np.isfinite([a[k] for k in ('mean','sd','raw_mean','raw_sd')]).all()
    assert a['sd']>0 and a['raw_sd']>0
    assert a['carried']>=0 and a['carried']<=32*r['incoming'][1]
    by_task=np.zeros(5,dtype=int)
    alloc=r['allocation']
    assert (not alloc and not rows and not r['active'] and not a['cost']) if m=='control' else (
        len(alloc)==47 and len(rows)==len(a['cost'])==4)
    for k,(t,num,spare,wish,taken) in enumerate(alloc):
        assert t==8*(k+1) and 0<=num<=4096-spare and spare==draws[t,0]
        assert (0<=wish<=min(20,num)) if m=='price' else wish==min(20,num)
        assert taken==min(wish,spare//2)==spare-draws[t,1]
    assert sum(h[-1] for h in alloc)==r['copies']
    for k,z in enumerate(rows):
        t=8*k
        by_task+=verify_rank(m,z,alloc[-4+k],t)
        tick,new,ls,ld=a['cost'][k]
        assert tick==t and new==len(z['src']) and new<=min(ls,ld)<=max(ls,ld)<=new*(32-t)
    copies=int(by_task.sum())
    assert a['first_steps']==2*copies and 0<=a['changed']<=2*copies
    assert 0<=a['other_changed']<=4096*32-2*copies
    assert r['active']==[[t,z,z] for t,z,_,_ in a['cost'] if z]
    assert a['occupied'][0]==r['incoming'][1]+2*sum(z for t,z,_,_ in a['cost'] if t==0)
    assert a['carried']+sum(ls+ld for t,z,ls,ld in a['cost'])==sum(a['occupied'])
    sig=tuple(r[k] for k in ('slots','first','rng','before','end'))
    return sig,dict(forks=copies,children_steps=sum(v[3] for v in a['cost']),
                    source_steps=sum(v[2] for v in a['cost']),carried=a['carried'],
                    active=sum(a['occupied']),fresh=int(draws[352:,1].sum()),terminal=n,success=ok,
                    safety=safety,changed=a['changed'],other_changed=a['other_changed'],
                    tasks=by_task.tolist(),cost=a['cost'])


def collect(jobs,arm,part,paired):
    job=jobs/('Fz'+arm.capitalize()+part.capitalize()+TAG)
    log=jobs.parent/'NIST-official'
    assert sha(job/'freeze.sha')==PIN and (log/(job.name+'.out')).read_text().endswith('DONE\n')
    start,n=INDEX[part]
    cards='6 7' if part=='second' else '0 1'
    text=(log/(job.name+'.log')).read_text()
    assert text.count('FROZEN_END ')==2 and text.count('FROZEN_BLOCK ')==2*n and 'SOLVER_FAULT' not in text
    assert 'HOST_RUN '+job.name+' '+cards+' 2b21af59b17d7dd645db68b61eb457d396cfbf9f ' in text
    folder=job/PREFIX
    for pattern,k in [('block-*.json',2),('fork-*.pt',2),('gradient-*.pt',1)]:
        assert len(list(folder.glob(pattern)))==n*k
    keys=CONTROL if arm=='control' else CANDIDATE
    mat=torch.empty((len(keys),n,D))
    records=[]
    for i in range(start,start+n):
        batch=[]
        for j in range(2):
            f=folder/f'block-{i}-{j}.json'
            g=folder/f'fork-{i}-{j}.pt'
            r=json.loads(f.read_bytes())
            rows=torch.load(g,weights_only=True,map_location='cpu')
            sig,summary=block(r,rows,arm,i,j)
            assert paired.setdefault((i,j),sig)==sig
            batch.append(dict(rank=j,meta=sha(f),panel=sha(g),**summary))
        file=folder/f'gradient-{i}.pt'
        d=torch.load(file,map_location='cpu',weights_only=True)
        assert tuple(d)==keys
        for j,k in enumerate(keys):
            y=d[k]
            assert y.dtype==torch.float32 and y.shape==(D,) and torch.isfinite(y).all()
            assert y.norm()>0 or k in ('first','swap')
            mat[j,i-start].copy_(y)
        records.append(dict(index=i,sha=sha(file),workers=batch))
    return mat,records


def form(cube):
    assert cube.ndim==3 and cube.isfinite().all()
    c,n,d=cube.shape
    prod=torch.zeros((c*n,c*n),dtype=torch.double)
    for v in cube.flatten(0,1).split(32768,dim=1):
        a=v.double()
        prod.addmm_(a,a.T)
    return prod.view(c,n,c,n).numpy()


def summary(records):
    rows=[r for b in records for r in b['workers']]
    result={k:sum(v[k] for v in rows) for k in ('forks','children_steps','source_steps','carried','active',
                                                'fresh','terminal','success','safety','changed','other_changed')}
    result['tasks']=np.sum([v['tasks'] for v in rows],axis=0).tolist()
    result['costs']=np.sum([np.array(v['cost'])[:,1:] for v in rows],axis=0).tolist() if rows[0]['cost'] else []
    result['steps']=4096*32*len(rows)
    assert sum(result['tasks'])==result['forks']
    assert result['active']==result['carried']+result['children_steps']+result['source_steps']
    return result


def run(jobs,mode):
    assert mode in ('pilot','formal')
    parts=['pilot'] if mode=='pilot' else ['first','second']
    paired={}
    records={m:[] for m in ('control',*ARMS)}
    raw={m:[] for m in ARMS}
    norm={m:[] for m in ARMS}
    for p in parts:
        base,rs=collect(jobs,'control',p,paired)
        records['control'].extend(rs)
        for m in ARMS:
            y,rs=collect(jobs,m,p,paired)
            records[m].extend(rs)
            norm[m].append(form(torch.cat([base[:1],y[:3]])))
            raw[m].append(form(y[3:]))
            del y
    assert len(set(z[2] for z in paired.values()))==len(paired)
    assert all(len(v)==len(paired)//2 for v in records.values())
    out=dict(mode=mode,version=CODE,source=PIN,actor=POLICY,nets=NETS,risk=RISK,law=LAW,fit=FIT,center=CENTER,
             repetitions=len(paired)//2,traffic={m:summary(v) for m,v in records.items()},files=records)
    if mode=='formal':
        out['study']=analyze({m:np.stack(v) for m,v in norm.items()},
                             {m:np.stack(v) for m,v in raw.items()})
    else:
        for x in list(norm.values())+list(raw.values()):
            assert len(x)==1 and np.isfinite(x[0]).all()
    return out


if __name__=='__main__':
    torch.set_num_threads(8)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))
