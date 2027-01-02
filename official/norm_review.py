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
from clean_law import full_catalog
from norm_bind import VERSIONS,RISK
DEVICES={'fnhb':['0','1'],'fcha':['6','7'],'ffhb':['2','3']}

BASE='f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5'
BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
LAB='2b21af59b17d7dd645db68b61eb457d396cfbf9f'
ACTUAL=('rows','both','turn')
R=2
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
    assert {'core/train.py','core/clean_four.py','core/clean_law.py','core/clean_engine.py','core/norm_draw.py','core/test_norm_draw.py','core/risk_draw.py','core/risk_coverage.py'}<=names


def fields(log,key):
    return [r.split()[1:] for r in log.splitlines() if r.startswith(key+' ')]


def events(log,tag,m,u,version,risk,cut=None):
    assert not any(w in log for w in ('SOLVER_FAULT','RuntimeError','Traceback','overflow - please increase','capacity overflow:'))
    host,=fields(log,'HOST_RUN')
    assert R==2 and m=='rows' and tag=='CleanRows'+tag[9:13]+'GrowplainS96U'+str(u)
    assert version==VERSIONS[tag[9:13]] and risk==('-' if tag[9:13]=='fnhb' else RISK)
    assert host==[tag,*DEVICES[tag[9:13]],LAB,version]
    mats=fields(log,'GLOBAL_MATERIAL')
    assert len(mats)==R
    for j in range(R):
        a,=[x for x in mats if x[0]==str(96+j)]
        b,=[x for x in fields(log,'POOL_START') if x[0]==str(96+j)]
        assert a[1:]==[str(66+j%2),b[2]]
        if j>=2:assert [str(96+j-2),*a[1:]] in mats
    assert {x[-1] for x in mats}=={'aa8548a75551c1f07271e92321e2cb23d7df32fbbff0955ee920ea97cc5ef679'}
    assert fields(log,'NATIVE_STATUS')==[['4096','1024','1048576','0','0','0']]*R
    assert not fields(log,'CLEAN_BOUNDS') and len(fields(log,'SOLVE_ENGINE'))==R
    assert all(x[0]=='n' for x in fields(log,'SOLVE_ENGINE'))
    for k in ['POOL_PARENT','POOL_TABLE','SEARCH_START','LIGHT_START','CLEAN_TABLE','CLEAN_FIRST','CLEAN_TARGET','GROW_BEFORE_UPDATE','POOL_START']:
        assert len(fields(log,k))==R,k
    data={}
    updates=fields(log,'POOL_UPDATE')
    if cut is None or cut==u:
        for key in ['TARGET_END','CLEAN_FROZEN']:
            assert len(fields(log,key))==R,key
        cut=u
    else:
        assert 0<cut<=u
        updates=[row for row in updates if int(row[1])<=cut]
    assert len(updates)==cut*R and len(fields(log,'GROW_ACTION'))==T*R
    for seed in map(str,range(96,96+R)):
        def one(k):
            line,=[a[1:] for a in fields(log,k) if a[0]==seed]
            return line
        assert one('POOL_PARENT')==[BASE,'113000','2260020','24117379072','1.5000001440057531e-05']
        assert one('POOL_TABLE')==[BANK,str(S)]
        assert ['control',seed,'113001','0.995','0.9','0.006','0.01'] in fields(log,'LIGHT_START')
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
        details=[x[1:] for x in fields(log,'ACTUAL_NOISE') if x[0]==seed]
        assert len(details)==32
        def bound(row,j):
            tick,mult,base,eff,old,ratio,recon,mean,square=map(float,row)
            assert tick==j and mult==.4 and 0.<base<1.e4
            assert abs(eff-.4*base)<1.e-6*base
            assert 0<=old<5.e-5 and 0<=ratio<1.e-5 and 0<=recon<1.e-5
            assert abs(mean)<.1 and .85<square<1.15
            return (old,ratio,recon)
        chk=[bound(row,j) for j,row in enumerate(details)]
        assert len({tuple(row[1:4]) for row in details})==1
        scale=dict(multiplier=.4,base4=float(details[0][2]),effective4=float(details[0][3]),
                   samples=32*4096,errors=[max(a) for a in zip(*chk)],token=stamp(sum(details,[])))
        data[seed]=dict(noise=scale,first=one('CLEAN_FIRST'),table=prob,weight=weight,
            rng=stamp([z for a in acts for z in a[2:4]]),before_update=one('GROW_BEFORE_UPDATE')[0],
            actions=stamp([a[4] for a in acts]),initial_rng=acts[0][2],last_lr=lr[-1],
            lr_sha=stamp([a[-1] for a in rows]),min_lr=min(lr),max_lr=max(lr))
    assert data['96']['lr_sha']==data['97']['lr_sha'] and data['96']['table']==data['97']['table']
    assert all(len({d[k] for d in data.values()})==1 for k in ('lr_sha','table','weight'))
    assert all(len({d[k] for d in data.values()})==R for k in ('initial_rng','rng','actions'))
    assert len({d['first'][0] for d in data.values()})==R
    return data


def starts(doc,seed,u,m,bad,risk,score,stamps,branch,tr):
    assert doc['ticks']==T*u and doc['mode']=='control' and doc['seed']==seed and doc['bank']==BANK
    assert doc['proposal']==dict(reference=risk,global_mass=1. if risk=='-' else .5,screen=CERT,variant=m if risk=='-' else 'norm-risk')
    cells=doc['slots']['cells'].long()
    p,q,cdf=law(cells,score,bad,m if risk=='-' else 'risk')
    assert (p>0).all() and torch.equal(p,q)==(risk=='-') and len(p)==262144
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
    roots,slots,ends,half,v,detail=segment_map(doc,a,s,u,w,branch,tr['trace'])
    total=v.sum(0)
    summary=dict(counts=total.tolist(),resets=nr,unique=int((doc['draws']>0).sum()),
        by_task=[v[cells%5==i].sum(0).tolist() for i in range(5)],proposal=d['q'],
        max_weight=float(w.max()),min_weight=float(w[p>0].min()),
        relative_ess=float(1/(q*ratio(p,q)**2).sum()),mask_hits=0)
    return roots,slots,ends,half,w,v,dict(summary,fork=detail)

from norm_reconcile import failures,measures,totals,segment_map


def release_ok(cut,leg,lag):
    # commit_guard.check runs after each update, then on each extra validation step.
    if not (0<cut<=leg and lag>=0):
        return False
    regular=32*(leg-cut)
    if lag<=regular:
        return lag%32==0 and lag<=352
    return regular<350 and lag<=350


def checkpoint(job,log,u,lr,leg=None):
    it=113000+u
    model,=job.glob(f'logs/rsl_rl/nist/*/model_{it}.pt')
    verified,=[r for r in fields(log,'VERIFIED') if r[0]==str(model)]
    assert verified[1]==str(T*u) and release_ok(u,u if leg is None else leg,int(verified[2])-T*u)
    assert [str(model),str(T*u)] in fields(log,'STAGED')
    c=load(model)
    assert c['iter']==it
    for key in ('actor_state_dict','critic_state_dict'):
        assert int(c[key]['obs_normalizer.count'])==24117379072+u*R*N
        assert all(torch.isfinite(x).all() for x in c[key].values())
    opt=c['optimizer_state_dict']
    assert [int(v['step']) for v in opt['state'].values()]==[2260020+20*u]*45
    assert [g['lr'] for g in opt['param_groups']]==[lr]
    return dict(sha=sha(model),iteration=it,adam=2260020+20*u,lr=lr,tail=int(verified[2])-T*u)


def audit(home,shared,tag,version,score,risk):
    assert re.fullmatch('Clean[A-Za-z]+GrowplainS96U[0-9]+',tag)
    m,ver,u=re.fullmatch(r'Clean('+'|'.join(t.capitalize() for t in METHODS)+r')([a-z]+)GrowplainS96U([0-9]+)',tag).groups()
    m=m.lower()
    u=int(u)
    assert u in (8,7000) and ver in DEVICES and m=='rows'
    actual=m in ACTUAL
    stage=shared/'work/NIST-official'/('clean130'+ver)
    check_version(stage,version)
    bad=full_catalog()
    assert not bad.any() and CERT=='8a39d2abd3999ab73c34db2476849cddf303ce389b35826850f9a700589b4a90'
    if ver=='fnhb':
        assert score is None and risk=='-'
        vector=torch.ones(S,dtype=torch.float64)
    else:
        assert score is not None and sha(score)==risk
        q=load(score)
        assert q['summary']['at']==128000 and risk==RISK
        vector=q['scores']
    work=home/'work/NIST-official'
    job=home/'work/jobs'/tag
    assert (job/'code.commit').read_text().strip()==version
    out=work/(tag+'.out')
    assert out.read_text().splitlines()[-1]=='DONE'
    logfile=work/(tag+'.log')
    log=logfile.read_text()
    data=events(log,tag,m,u,version,risk)
    ck=checkpoint(job,log,u,data['96']['last_lr'])
    report=dict(run=tag,method=m,updates=u,code=version,parent=BASE,bank=BANK,screen=CERT,
                score=risk,sha_log=sha(logfile),sha_out=sha(out),sha_launch=sha(work/f'{tag}.sh'),
                checkpoint=ck,streams=data,files={},seeds={},steps=u*R*N)
    folder=home/'training/target20/search'/tag
    mm=[]
    for seed in range(96,96+R):
        def item(name):
            f=folder/f'{name}-{seed}.pt'
            report['files'][f.name]=sha(f)
            return load(f)
        doc=item('control')
        cov=item('coverage-control')
        z=starts(doc,seed,u,m,bad,risk,vector,data[str(seed)],item('fork') if ver=='ffhb' else None,item('pool'))
        r=failures(cov,z,u,R)
        assert [str(seed),str(T*u),str(r['resets'])] in fields(log,'CLEAN_FROZEN')
        assert f"TARGET_END control {seed} {T*u} {r['resets']} {r['counts']}" in log.splitlines()
        mm.append(measures(item('global'),cov,u,R))
        tr=item('pool')
        assert tr['bank']==BANK and tr['seed']==seed and tr['trace'].shape==(T*u,6)
        assert torch.isfinite(tr['trace']).all()
        report['seeds'][str(seed)]=r
        del doc,cov,z
    report['conditional']=totals(mm)
    logged=fields(log,'NORM143')
    assert len(logged)==R and all(x[1:4]==['1','1','0.1'] for x in logged)
    assert len({int(x[0]) for x in logged})==R
    assert len(fields(log,'FORK_END'))==(R if ver=='ffhb' else 0)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('home',type=Path)
    p.add_argument('shared',type=Path)
    p.add_argument('tag')
    p.add_argument('version')
    p.add_argument('--score',type=Path)
    p.add_argument('--risk',default='-')
    torch.set_num_threads(4)
    print(json.dumps(audit(**vars(p.parse_args())),allow_nan=False,sort_keys=True))
