"""Reconcile the simulator, slot, probability and training ledgers for one clean run.

Inputs are local sealed files. The output omits slot IDs and individual records.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from clean_law import CERT,METHODS,law,ratio
from initial_mask import read

BASE='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
LAB='2b21af59b17d7dd645db68b61eb457d396cfbf9f'
ACTUAL=('rows','both','turn')
T=32
W=4096
N=T*W
S=262144


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()


def fp(*xs):
    h=hashlib.sha256()
    for x in xs:h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()


def load(path):
    return torch.load(path,map_location='cpu',weights_only=False)


def check_version(folder,expected):
    assert sha(folder/'version.sha')==expected
    names=set()
    for line in (folder/'version.sha').read_text().splitlines():
        h,f=line.split()
        assert not f.startswith('/') and '..' not in f and f not in names
        assert sha(folder/f)==h
        names.add(f)
    assert {'core/train.py','core/clean_four.py','core/clean_law.py','core/clean_engine.py','clean_build.py'}<=names


def fields(log,key):
    return [r.split()[1:] for r in log.splitlines() if r.startswith(key+' ')]


def events(log,tag,m,u,version,risk,cut=None):
    assert not any(w in log for w in ('SOLVER_FAULT','RuntimeError','Traceback','overflow - please increase','capacity overflow:'))
    host,=fields(log,'HOST_RUN')
    assert host[0]==tag and host[3:]==[LAB,version] and int(host[2])==int(host[1])+1
    assert fields(log,'CLEAN_BOUNDS')==[['4096','384','262144']]*2
    for k in ['POOL_PARENT','POOL_TABLE','SEARCH_START','LIGHT_START','CLEAN_TABLE','CLEAN_FIRST','CLEAN_TARGET','GROW_BEFORE_UPDATE','POOL_START']:
        assert len(fields(log,k))==2,k
    data={}
    updates=fields(log,'POOL_UPDATE')
    if cut is None or cut==u:
        for key in ['TARGET_END','CLEAN_FROZEN']:
            assert len(fields(log,key))==2,key
        cut=u
    else:
        assert 0<cut<=u
        updates=[row for row in updates if int(row[1])<=cut]
    assert len(updates)==cut*2 and len(fields(log,'GROW_ACTION'))==64
    for seed in ('80','81'):
        def one(k):
            line,=[a[1:] for a in fields(log,k) if a[0]==seed]
            return line
        assert one('POOL_PARENT')==[BASE,'84000','1680020','16515203072','5.0625003495952114e-05']
        assert one('POOL_TABLE')==[BANK,str(S)]
        assert ['control',seed,'84001','0.995','0.9','0.006','0.01'] in fields(log,'LIGHT_START')
        assert [tag,seed,'0.006',str(u)] in fields(log,'SEARCH_START')
        prob,weight=one('CLEAN_TABLE')
        assert one('CLEAN_TARGET')==[m,CERT,risk,prob]
        assert one('POOL_START')[0]==risk and one('POOL_START')[-1]==prob
        rows=[a for a in updates if a[0]==seed]
        assert [(int(i),float(ent)) for _,i,ent,_ in rows]==[(i,.006) for i in range(1,cut+1)]
        lr=[float(a[-1]) for a in rows]
        assert min(lr)>=9.99e-6 and max(lr)<=.010001
        acts=[a for a in fields(log,'GROW_ACTION') if a[0]==seed]
        assert [int(a[1]) for a in acts]==list(range(T))
        assert all(len(a)==5 and a[2]!=a[3] for a in acts)
        assert all(re.fullmatch('[0-9a-f]{64}',x) for a in acts for x in a[2:])
        assert all(a[3]==b[2] for a,b in zip(acts,acts[1:]))
        def stamp(s):return hashlib.sha256(' '.join(s).encode()).hexdigest()
        data[seed]=dict(first=one('CLEAN_FIRST'),table=prob,weight=weight,
            rng=stamp([z for a in acts for z in a[2:4]]),before_update=one('GROW_BEFORE_UPDATE')[0],
            actions=stamp([a[4] for a in acts]),initial_rng=acts[0][2],last_lr=lr[-1],
            lr_sha=stamp([a[-1] for a in rows]),min_lr=min(lr),max_lr=max(lr))
    assert data['80']['lr_sha']==data['81']['lr_sha'] and data['80']['table']==data['81']['table']
    return data


def starts(doc,seed,u,m,bad,risk,score,stamps):
    assert doc['ticks']==T*u and doc['mode']=='control' and doc['seed']==seed and doc['bank']==BANK
    assert doc['proposal']==dict(reference=risk,global_mass=1. if m in ('base','rows') else .5,screen=CERT,variant=m)
    cells=doc['slots']['cells'].long()
    p,q,cdf=law(cells,score,bad,m)
    w=ratio(p,q).float()
    assert torch.equal(doc['p'],p) and torch.equal(doc['q'],q)
    assert stamps['table']==fp(p,q) and stamps['weight']==fp(w)
    d=doc['draw_summary']
    assert d['seed']==760000+seed and d['tick']==T*u and d['after']==d['reset_offset']==[]
    assert torch.equal(d['versions'],q[None]) and torch.equal(d['per_version'],doc['draws'][None])
    nr=d['total']
    z=d['uniforms']
    assert z.shape==(nr,) and z.dtype==torch.float64 and z.min()>=0 and z.max()<1
    a,s=d['resets'].long().T.contiguous()
    assert a.shape==s.shape==(nr,) and torch.equal(a[:W],torch.arange(W))
    assert torch.equal(torch.searchsorted(cdf,z,right=True),s)
    assert torch.equal(s[:W],doc['first']) and torch.equal(torch.bincount(s,minlength=S),doc['draws'])
    assert stamps['first']==[fp(z[:W]),fp(s[:W]),fp(w[s[:W]])]
    assert not doc['draws'][bad].any() and int(a.max())<=(u*T+1)*W-1
    # Each reset occurs before the action it labels. End-of-run resets have zero exposure.
    index=a.remainder(W)*(T*u+1)+a//W
    k=index.argsort()
    clock=index[k]
    assert (clock.diff()>0).all()
    stop=torch.cat((clock[1:],clock.new_tensor([(T*u+1)*W])))
    span=stop.minimum((clock//(T*u+1)+1)*(T*u+1)-1)-clock
    complete=(stop//(T*u+1)==clock//(T*u+1))
    assert (span>=0).all() and (span<=350).all() and span.sum()==N*u and complete.sum()==nr-W
    stats=doc['slots']['counts']
    assert stats.shape==(3,S,8) and not stats[[0,2]].any() and (stats>=0).all()
    v=stats[1]
    for i,j in ((1,0),(2,1),(3,2),(4,3),(5,6),(6,4),(6,7),(7,2)):
        assert (v[:,i]<=v[:,j]).all()
    assert torch.equal(v[:,0],torch.zeros(S,dtype=torch.long).scatter_add_(0,s[k],span))
    assert torch.equal(v[:,1],torch.bincount(s[k][complete],minlength=S))
    total=v.sum(0)
    summary=dict(counts=total.tolist(),resets=nr,unique=int((doc['draws']>0).sum()),
        by_task=[v[cells%5==i].sum(0).tolist() for i in range(5)],proposal=d['q'],
        max_weight=float(w.max()),min_weight=float(w[p>0].min()),
        relative_ess=float(1/(q*ratio(p,q)**2).sum()),mask_hits=0)
    return a[k][complete],s[k][complete],(a[k]+(span-1)*W)[complete],w,v,summary

def failures(cov,inputs,u,actual):
    roots,slots,ends,w,v,r=inputs
    assert cov['fields']==['index','root','slot','safety','weight','normalized_weight','draw_multiplicity']
    assert cov['loss'] and cov['ticks']==T*u and cov['n']==W
    h=cov['rows']
    assert h.shape==(int(v[:,2].sum()),7) and torch.isfinite(h).all()
    ix,root,slot,safe=h[:,:4].long().T.contiguous()
    assert torch.equal(h[:,:4],h[:,:4].long()) and (ix.diff()>0).all()
    assert ((safe==0)|(safe==1)).all() and safe.sum()==v[:,3].sum()
    assert torch.equal(torch.bincount(slot,minlength=S),v[:,2])
    assert torch.equal(torch.bincount(slot[safe.bool()],minlength=S),v[:,3])
    # All episode IDs remain in their reset lanes. Check both ends and the exact slot.
    key=ix.remainder(W)*(T*u+1)+ix//W
    pos=torch.searchsorted(ends.remainder(W)*(T*u+1)+ends//W,key)
    assert torch.equal(ix,ends[pos]) and torch.equal(roots[pos],root) and torch.equal(slots[pos],slot)
    z=h[:,6]
    assert (z==z.long()).all() and ((z>=0)&(z<=4)).all()
    assert torch.equal(h[:,4],w[slot].double()) and (h[:,5]>0).all()
    rate=h[:,4]/h[:,5]
    assert (rate>=.2-1e-6).all() and (rate<=3.4+1e-6).all()
    assert ((z>=rate.floor()-1e-7)&(z<=rate.ceil()+1e-7)).all()
    assert not len(z) or (z-rate).abs().max()<1.+1.e-7
    d=cov['step_draws']
    assert d.shape==(u,3) and (d[:,1]==N).all() and (d[:,0]+d[:,2]<=N).all()
    if not actual:
        assert (z==1).all() and (rate==1).all() and (d[:,0]==N).all() and not d[:,2].any()
    r.update(failure_multiplicity=torch.bincount(z.long(),minlength=5).tolist(),
        failure_draws=int(z.sum()),expected_failure_draws=float(rate.sum()),unique_rows=int(d[:,0].sum()),
        repeated_rows=int(d[:,2].sum()),weighted_failures=float(h[:,4].sum()),
        sampled_weighted_failures=float((z*h[:,5]).sum()))
    return r


def measures(doc,cov,u,actual):
    assert doc['tick']==u*T
    keys=list(doc['summary'])
    assert keys==([*range(1,u+1)] if actual else [1,*range(100,u+1,100)])
    m=torch.stack(list(doc['summary'].values()))
    assert m.shape==(len(keys),8) and m.dtype==torch.float64 and torch.isfinite(m).all()
    a,b,c,i,j,f,g,q=m.T
    assert (a>0).all() and (b>=0).all() and (c>=0).all() and (q>0).all()
    assert (b<=a+1.e-7*a).all() and (f>=.05-1.e-10).all() and (g<=.85+1.e-10).all()
    assert (i+j<=N).all() and (i>=N//4).all() and (j>=0).all()
    if actual:
        assert torch.equal(m[:,3:5],cov['step_draws'][:,[0,2]])
    return m


def totals(mm,actual):
    assert len(mm)==2 and mm[0].shape==mm[1].shape
    # Different workers use independent offsets, then average their gradients.
    x=(mm[0]+mm[1])[:,:3]/4.
    def one(x):
        a,b,c=x.mean(0).tolist()
        return dict(n=len(x),uniform=a,norm=b,full_error_est=c,reduction=1-b/a,
                    min_reduction=float((1-x[:,1]/x[:,0]).min()),
                    max_reduction=float((1-x[:,1]/x[:,0]).max()))
    return dict(applied=actual,overall=one(x),by_measurement_block=[one(y) for y in x.split(100)],
                unique_fraction=float((mm[0][:,3]+mm[1][:,3]).mean()/(2*N)))


def checkpoint(job,log,u,lr):
    it=84000+u
    model,=job.glob(f'logs/rsl_rl/nist/*/model_{it}.pt')
    verified,=[r for r in fields(log,'VERIFIED') if r[0]==str(model)]
    assert verified[1]==str(T*u) and T*u<=int(verified[2])<=T*u+350
    assert [str(model),str(T*u)] in fields(log,'STAGED')
    c=load(model)
    assert c['iter']==it
    for key in ('actor_state_dict','critic_state_dict'):
        assert int(c[key]['obs_normalizer.count'])==16515203072+u*2*N
        assert all(torch.isfinite(x).all() for x in c[key].values())
    opt=c['optimizer_state_dict']
    assert [int(v['step']) for v in opt['state'].values()]==[1680020+20*u]*45
    assert [g['lr'] for g in opt['param_groups']]==[lr]
    return dict(sha=sha(model),iteration=it,adam=1680020+20*u,lr=lr,tail=int(verified[2])-T*u)


def audit(home,shared,tag,version,score,risk):
    assert re.fullmatch('Clean[A-Za-z]+GrowplainS80U[0-9]+',tag)
    m,ver,u=re.fullmatch(r'Clean('+'|'.join(t.capitalize() for t in METHODS)+r')([a-z]+)GrowplainS80U([0-9]+)',tag).groups()
    m=m.lower()
    u=int(u)
    assert 0<u<=4000
    actual=m in ACTUAL
    stage=shared/'work/NIST-official'/('clean130'+ver)
    check_version(stage,version)
    bad,row=read(shared/'training/screen130/v1',0,CERT)
    assert row['drop']==bad.sum()==17
    if m in ('base','rows'):
        assert score is None and risk=='-'
        vector=torch.ones(S,dtype=torch.float64)
    else:
        assert score is not None and sha(score)==risk
        q=load(score)
        assert q['bank']==BANK and q['screen']==CERT
        vector=q['scores']
    work=home/'work/NIST-official'
    job=home/'work/jobs'/tag
    assert (job/'code.commit').read_text().strip()==version
    out=work/(tag+'.out')
    assert out.read_text().splitlines()[-1]=='DONE'
    logfile=work/(tag+'.log')
    log=logfile.read_text()
    data=events(log,tag,m,u,version,risk)
    ck=checkpoint(job,log,u,data['80']['last_lr'])
    report=dict(run=tag,method=m,updates=u,code=version,parent=BASE,bank=BANK,screen=CERT,
                score=risk,sha_log=sha(logfile),sha_out=sha(out),sha_launch=sha(work/f'run{tag}.sh'),
                checkpoint=ck,streams=data,files={},seeds={},steps=u*2*N)
    folder=home/'training/target20/search'/tag
    mm=[]
    for seed in (80,81):
        def item(name):
            f=folder/f'{name}-{seed}.pt'
            report['files'][f.name]=sha(f)
            return load(f)
        doc=item('control')
        cov=item('coverage-control')
        z=starts(doc,seed,u,m,bad,risk,vector,data[str(seed)])
        r=failures(cov,z,u,actual)
        assert [str(seed),str(T*u),str(r['resets'])] in fields(log,'CLEAN_FROZEN')
        assert f"TARGET_END control {seed} {T*u} {r['resets']} {r['counts']}" in log.splitlines()
        mm.append(measures(item('four'),cov,u,actual))
        tr=item('pool')
        assert tr['bank']==BANK and tr['seed']==seed and tr['trace'].shape==(T*u,6)
        assert torch.isfinite(tr['trace']).all()
        report['seeds'][str(seed)]=r
        del doc,cov,z
    report['conditional']=totals(mm,actual)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('home',type=Path)
    p.add_argument('shared',type=Path)
    p.add_argument('tag')
    p.add_argument('version')
    p.add_argument('--score',type=Path)
    p.add_argument('--risk',default='-')
    torch.set_num_threads(2)
    print(json.dumps(audit(**vars(p.parse_args())),allow_nan=False,sort_keys=True))
