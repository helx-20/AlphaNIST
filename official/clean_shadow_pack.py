"""Validate raw two-card shadow records and form sufficient paired inner products on CPU."""
from pathlib import Path
import hashlib
import json
import re
import sys
import torch
from clean_shadow_stats import METHODS,N

ORIGIN='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
RISK='0917720143cc0f25a61cf366ed0740a7f7e2622dbb51a7ed08010734f338d801'
CERT='63ced9898430846558861e9382797f93da7394ffd276be57e7ee205bf3b2c7d1'
VERSION='29cc2e3c5c5bec538ee36e5a7b35475e427b91e3a79472fa220009191c266b8d'
RAW='dd04b20ad01dbabd4480d91d235b03037dcf260222efea38f38afb5d1608d834'
WIDTH=1749136


def digest(f):
    with f.open('rb') as p:
        return hashlib.file_digest(p,'sha256').hexdigest()


def valid(h):
    assert re.fullmatch('[a-f0-9]{64}',h)


def check(rec,arm,part,index,rank,law):
    ix=(100 if part=='pilot' else 500)+(100 if arm=='both' else 0)+index
    assert rec['index']==ix and rec['rank']==rank and rec['arm']==arm
    assert rec['seed']==54130000+20*ix+rank
    assert rec['part']==part and rec['trial']==index and rec['actor']==ORIGIN
    assert rec['score']==(RISK if arm=='both' else '-') and rec['screen']==CERT and rec['table']==law
    for key in ('initial','initial_net','material','first_rng','resets','table'):
        valid(rec[key])
    assert len(rec['count'])==len(rec['check'])==3 and len(rec['windows'])==2
    assert rec['starts']==4096+sum(c[1] for c in rec['count']) and 0<rec['slots']<=rec['starts']
    for count,weights in zip(rec['count'],rec['check'],strict=True):
        assert len(count)==5 and min(count)==count[0]==0 and sum(count[2:])==count[1]
        a,b=weights
        assert 0<a<=2 and a*a-1.e-12<=b<=2*a+1.e-12
        if arm=='base':
            assert a==b==1
    for j,w in enumerate(rec['windows']):
        assert w['serial']==ix*2+j and w['start']==j*64
        valid(w['data'])
        valid(w['mass'])
        if rank==0:
            valid(w['sha'])
        else:
            assert 'sha' not in w
        trial=part=='pilot'
        if trial:
            assert torch.tensor(w['repeat_error']).shape==(6,2)
            assert torch.tensor(w['repeat_error']).max()<1.e-4
        else:
            assert w['repeat_error'] is None
        reps=w['samples']
        assert [x['repetition'] for x in reps]==([0,1,0] if trial else [0,1])
        assert reps[0]['first']!=reps[1]['first']
        if trial:
            assert reps[0]['first']==reps[2]['first']
        for r in reps:
            assert r['seed']==73100000+64*w['serial']+16*rank+8*r['repetition']
            valid(r['first'])
            phase,best,changed=r['approx']
            assert 0<=best<=phase+1.e-12 and 0<=changed<=1
            assert set(r['methods'])==set(METHODS)
            for s in r['methods'].values():
                for k in ('norm','selection','vector'):
                    valid(s[k])
                assert len(s['rates'])==20 and all(9.99e-6<=a<=.010001 for a in s['rates'])
            assert len({s['norm'] for s in r['methods'].values()})==1


def combine(x):
    # Keep inner products in float64 even for tiny changes between two draws.
    n=x.shape[0]
    assert x.shape==(n,2,6,2,WIDTH) and x.dtype==torch.float32
    g=torch.zeros((2,n*6,n*6),dtype=torch.float64)
    w=torch.zeros((2,n,6),dtype=torch.float64)
    for b in range(0,WIDTH,65536):
        z=x[...,b:b+65536].double()
        avg=z.mean(1).permute(2,0,1,3).reshape(2,n*6,-1)
        g+=avg@avg.mT
        diff=z[:,0]-z[:,1]
        w+=diff.square().sum(-1).permute(2,0,1)*.5
    return dict(gram=g.reshape(2,n,6,n,6).tolist(),within=w.tolist())


def pack(home,tag,script,law):
    m=re.fullmatch('Shadow130(Pilot|Formal)(Base|Both)[a-z]',tag)
    part,arm=[t.lower() for t in m.groups()]
    n=1 if part=='pilot' else N
    if arm=='base':
        assert law==RAW
    valid(law)
    root=home/'work/NIST-official'
    log=root/(tag+'.log')
    launch=root/('run'+tag+'.sh')
    out=root/(tag+'.out')
    assert digest(launch)==script and out.read_text().splitlines()[-1]=='DONE'
    assert (home/'work/jobs'/tag/'code.commit').read_text().strip()==VERSION
    s=log.read_text()
    assert not any(x in s for x in ('Traceback','capacity overflow:','overflow - please increase','RuntimeError','SOLVER_FAULT'))
    def rows(key):
        return [x.split()[1:] for x in s.splitlines() if x.startswith(key+' ')]
    assert rows('CLEAN_BOUNDS')==[['4096','384','262144']]*2
    assert len(rows('SHADOW_PAIRED'))==n*2
    assert len(rows('SHADOW_BEGIN'))==len(rows('SHADOW_END'))==2
    assert len(rows('POOL_PARENT'))==2 and all(x[1:5]==[ORIGIN,'84000','1680020','16515203072'] for x in rows('POOL_PARENT'))
    path=home/'training/target20/search'/tag
    seen,setups,files,meta=set(),{}, {},[]
    for i in range(n):
        both=[]
        for r in (0,1):
            f=path/f'window-{i}-{r}.json'
            files[f.name]=digest(f)
            rec=json.loads(f.read_text())
            check(rec,arm,part,i,r,law)
            assert rec['first_rng'] not in seen
            seen.add(rec['first_rng'])
            init=rec['initial_net']
            assert setups.setdefault(r,(init,rec['material']))==(init,rec['material'])
            assert [str(r),part,arm,ORIGIN,init,law] in rows('SHADOW_BEGIN')
            assert [str(r),part,arm,ORIGIN,init] in rows('SHADOW_END')
            both.append(rec)
        meta.append(both)
    assert setups[0][0]==setups[1][0] and len(files)==2*n
    windows={}
    for j,start in enumerate((0,64)):
        x=torch.empty((n,2,6,2,WIDTH),dtype=torch.float32)
        rates=[]
        for i,both in enumerate(meta):
            f=path/f'pair-{i}-{start}.pt'
            files[f.name]=digest(f)
            assert files[f.name]==both[0]['windows'][j]['sha']
            data=torch.load(f,map_location='cpu',weights_only=True)
            assert data.shape==x[i].shape and data.dtype==x.dtype and torch.isfinite(data).all()
            x[i].copy_(data)
            for rep in (0,1):
                for k,method in enumerate(METHODS):
                    p,q=[a['windows'][j]['samples'][rep]['methods'][method] for a in both]
                    assert p['rates']==q['rates']
                    assert hashlib.sha256(data[rep,k].numpy().tobytes()).hexdigest()==p['vector']==q['vector']
                    rates.append(p['rates'])
        windows[start]=combine(x)
        del x
        windows[start]['rates']=torch.tensor(rates,dtype=torch.float64).view(n,2,6,20).tolist()
        windows[start]['forecast']=[[y['approx'] for a in both
                                     for y in a['windows'][j]['samples'][:2]] for both in meta]
    return dict(tag=tag,method=arm,mode=part,methods=METHODS,count=n,files=files,law=law,screen=CERT,
                actor=ORIGIN,risk=RISK if arm=='both' else '-',solver=VERSION,launch=script,
                log=digest(log),out=digest(out),initial=setups[0][0],windows=windows,
                counts=[[a['count'] for a in both] for both in meta])


if __name__=='__main__':
    torch.set_num_threads(4)
    h,t,s,l=sys.argv[1:]
    print(json.dumps(pack(Path(h),t,s,l),allow_nan=False,sort_keys=True))
