"""Validate four-pool native shadow records and form sufficient paired inner products on CPU."""
from pathlib import Path
import hashlib
import json
import re
import sys
import torch
METHODS=('same','single','gsza','equal','double','gdza','gqna','gqza')
M=(1,1,1,2,2,2,4,4)
N=48

ORIGIN='f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5'
RISK='0917720143cc0f25a61cf366ed0740a7f7e2622dbb51a7ed08010734f338d801'
CERT='8a39d2abd3999ab73c34db2476849cddf303ce389b35826850f9a700589b4a90'
VERSION='28036e54cc0870effdc0652ecab89c4c865d5c8a201e0f4e153f73e062dda214'
RAW='7533e6d5eece0dee970bff2a0394d37dbb34cc265b1d65d33970f1223d4719ef'
WIDTH=1749136


def digest(f):
    with f.open('rb') as p:
        return hashlib.file_digest(p,'sha256').hexdigest()


def valid(h):
    assert re.fullmatch('[a-f0-9]{64}',h)


def check(rec,arm,part,index,rank,law):
    ix=(1200 if part=='pilot' else 1300)+index
    assert arm=='base' and rec['material']=='aa8548a75551c1f07271e92321e2cb23d7df32fbbff0955ee920ea97cc5ef679'
    assert rec['index']==ix and rec['rank']==rank and rec['arm']==arm
    assert rec['seed']==54130000+20*ix+rank
    assert rec['part']==part and rec['trial']==index and rec['actor']==ORIGIN
    assert rec['score']==(RISK if arm=='both' else '-') and rec['screen']==CERT and rec['table']==law
    for key in ('initial','initial_net','material','first_rng','resets','table'):
        valid(rec[key])
    assert len(rec['count'])==len(rec['check'])==3 and len(rec['windows'])==1
    assert rec['starts']==4096+sum(c[1] for c in rec['count']) and 0<rec['slots']<=rec['starts']
    for count,weights in zip(rec['count'],rec['check'],strict=True):
        assert len(count)==5 and min(count)==count[0]==0 and sum(count[2:])==count[1]
        a,b=weights
        assert 0<a<=2 and a*a-1.e-12<=b<=2*a+1.e-12
        if arm=='base':
            assert a==b==1
    for j,w in enumerate(rec['windows']):
        assert w['serial']==ix*2+j and w['start']==64
        valid(w['batch']);valid(w['energy']);valid(w['data'])
        assert torch.isfinite(torch.tensor([w['four'],w['output']])).all()
        if index%4!=3:
            assert set(w)=={'serial','start','batch','data','energy','four','output'}
            continue
        valid(w['data'])
        valid(w['mass'])
        if rank==0:
            valid(w['sha'])
        else:
            assert 'sha' not in w
        trial=part=='pilot'
        if trial:
            assert torch.tensor(w['repeat_error']).shape==(8,2)
            assert torch.tensor(w['repeat_error']).max()<1.e-4
        else:
            assert w['repeat_error'] is None
        reps=w['samples']
        assert [x['repetition'] for x in reps]==([0,1,0] if trial else [0,1])
        assert reps[0]['first']!=reps[1]['first']
        if trial:
            assert reps[0]['first']==reps[2]['first']
        for r in reps:
            assert r['seed']==75300000+256*w['serial']+64*rank+32*r['repetition']
            valid(r['first'])
            assert 0<=r['matched_error']<1.e-5
            assert len(r['approx'])==8 and 0<=r['gauge_gap']<1.e-4
            for k,(lo,hi,e) in enumerate(r['approx']):
                assert 1<=lo<=hi<=20 and 0<=e<=1.e-7
                if k==0:assert lo==hi==5
                if k==3:assert lo==2 and hi==3
            for a,b in ((1,2),(4,5),(6,7)):assert r['approx'][a]==r['approx'][b]
            assert set(r['methods'])==set(METHODS)
            for s in r['methods'].values():
                for k in ('norm','selection','vector'):
                    valid(s[k])
                t=torch.tensor(s['gauge'],dtype=torch.float64)
                assert t.shape==(20,7) and torch.isfinite(t).all() and torch.equal(t[1:,0],t[:-1,1])
                p,q,raw,c,wgt,ent,pol=t.T
                assert (raw*c>=0.).all() and (c.abs()<=raw.abs()*(1.+1.e-6)).all()
                assert abs(float(wgt.mean())-1.)<1.e-7 and (wgt>0).all()
                assert float(p[0])==.05482359603047371 and (p>0).all() and (q>0).all()
                torch.testing.assert_close(-.006*wgt/p,ent,rtol=1.e-12,atol=1.e-12)
                torch.testing.assert_close(ent+pol,raw,rtol=1.e-12,atol=1.e-12)
                assert len(s['rates'])==20 and all(9.99e-6<=a<=.010001 for a in s['rates'])
            assert len({s['norm'] for s in r['methods'].values()})==1


def combine(x):
    n=x.shape[0]
    assert x.shape==(n,2,8,2,WIDTH) and x.dtype==torch.float32
    g=torch.zeros((2,n*16,n*16),dtype=torch.float64)
    for b in range(0,WIDTH,32768):
        z=x[...,b:b+32768].double()
        flat=z.permute(3,0,1,2,4).reshape(2,n*16,-1)
        g.baddbmm_(flat,flat.mT)
    lengths=g.diagonal(dim1=1,dim2=2).sqrt()
    assert torch.isfinite(g).all() and lengths.min()>0
    angular=g[1]/lengths[1,:,None]/lengths[1,None,:]
    full=torch.cat((g,angular.unsqueeze(0))).view(3,n,2,8,n,2,8)
    avg=full.mean((2,5))
    diag=full.reshape(3,n*16,n*16).diagonal(dim1=1,dim2=2).reshape(3,n,2,8)
    within=2*(diag.mean(2)-avg.reshape(3,n*8,n*8).diagonal(dim1=1,dim2=2).reshape(3,n,8))
    assert torch.isfinite(within).all() and within.min()>=-1.e-14
    return dict(gram=avg.tolist(),within=within.tolist(),length=lengths.reshape(2,n,2,8).tolist())


def pack(home,tag,script,law):
    m=re.fullmatch('RankedReplay(Pilot|Formal)(Base|Both)[a-z]',tag)
    part,arm=[t.lower() for t in m.groups()]
    n=1 if part=='pilot' else N
    assert arm=="base"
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
    assert not rows('CLEAN_BOUNDS')
    assert rows('NATIVE_STATUS')==[['4096','1024','1048576','0','0','0']]*4
    assert rows('SOLVE_ENGINE')==[['n','0','0','0','8192','[525312,','525312]']]*4
    assert len(rows('POOL_START'))==2 and all(t[-1]==RAW for t in rows('POOL_START'))
    assert len(rows('SHADOW_PAIRED'))==n*8 and len(rows('RANKED_METHODS'))==2
    assert len(rows('SHADOW_BEGIN'))==len(rows('SHADOW_END'))==2
    assert len(rows('POOL_PARENT'))==2 and all(x[1:5]==[ORIGIN,'113000','2260020','24117379072'] for x in rows('POOL_PARENT'))
    path=home/'training/target20/search'/tag
    seen,setups,files,meta=set(),{}, {},[]
    for i in range(n*4):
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
    assert setups[0][0]==setups[1][0] and len(files)==8*n
    x=torch.empty((n,2,8,2,WIDTH),dtype=torch.float32)
    rates=[]
    traces=[]
    frozen=[]
    for base in range(n):
        i=base*4+3
        for r in (0,1):
            parts=[meta[h][r]['windows'][0] for h in range(i-3,i+1)]
            assert parts[-1]['retained']==[e['batch'] for e in parts]
            assert all(len({e[k] for e in parts})==4 for k in ('data','energy','batch'))
        orig=torch.tensor([[meta[h][r]['windows'][0]['four'] for h in range(i-3,i+1)]
                            for r in (0,1)],dtype=torch.float64)
        frozen.append([float(orig[:,:m].mean()) for m in M])
        f=path/f'pair-{i}-64.pt'
        files[f.name]=digest(f)
        assert files[f.name]==meta[i][0]['windows'][0]['sha']
        data=torch.load(f,map_location='cpu',weights_only=True)
        assert data.shape==x[base].shape and data.dtype==x.dtype and torch.isfinite(data).all()
        x[base].copy_(data)
        for rep in (0,1):
            for k,m in enumerate(METHODS):
                a,b=[meta[i][r]['windows'][0]['samples'][rep]['methods'][m] for r in (0,1)]
                assert a['rates']==b['rates'] and a['selection']!=b['selection']
                assert a['vector']==b['vector']==hashlib.sha256(data[rep,k].numpy().tobytes()).hexdigest()
                assert a['gauge']==b['gauge']
                traces.append(a['gauge'])
                rates.append(a['rates'])
    assert len(files)==9*n and {f.name for f in path.iterdir() if f.name.startswith(('pair-','window-'))}==set(files)
    return dict(tag=tag,part=part,n=n,methods=METHODS,initial=setups[0][0],launch=script,files=files,log=digest(log),
                terminal=digest(out),solver=VERSION,actor=ORIGIN,screen=CERT,law=law,counts=[[v['count'] for v in row] for row in meta],
                frozen=frozen,gauge=torch.tensor(traces,dtype=torch.float64).reshape(n,2,8,20,7).tolist(),
                rates=torch.tensor(rates,dtype=torch.float64).reshape(n,2,8,20).tolist(),**combine(x))


if __name__=='__main__':
    torch.set_num_threads(4)
    report=pack(Path(sys.argv[1]),sys.argv[2],sys.argv[3],RAW)
    with open(sys.argv[4],'x') as f:
        json.dump(report,f,sort_keys=True,allow_nan=False,separators=(',',':'))
