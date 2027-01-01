"""Validate raw two-card shadow records and form sufficient paired inner products on CPU."""
from pathlib import Path
import hashlib
import json
import re
import sys
import torch
METHODS=('same','single','equal','double','prefix')
N=24

ORIGIN='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
RISK='0917720143cc0f25a61cf366ed0740a7f7e2622dbb51a7ed08010734f338d801'
CERT='63ced9898430846558861e9382797f93da7394ffd276be57e7ee205bf3b2c7d1'
VERSION='da7ef4ee1ef52d591a85690dfc4b2684e284e36d19ce16cff12a0540384be5cd'
RAW='dd04b20ad01dbabd4480d91d235b03037dcf260222efea38f38afb5d1608d834'
WIDTH=1749136


def digest(f):
    with f.open('rb') as p:
        return hashlib.file_digest(p,'sha256').hexdigest()


def valid(h):
    assert re.fullmatch('[a-f0-9]{64}',h)


def check(rec,arm,part,index,rank,law):
    ix=(800 if part=='pilot' else 900)+index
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
        valid(w['left']);valid(w['energy'])
        if index%2==0:
            assert set(w)=={'serial','start','left','data','energy'}
            continue
        valid(w['data'])
        valid(w['mass'])
        if rank==0:
            valid(w['sha'])
        else:
            assert 'sha' not in w
        trial=part=='pilot'
        if trial:
            assert torch.tensor(w['repeat_error']).shape==(5,2)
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
            assert 0<=r['matched_error']<1.e-5
            assert len(r['approx'])==5
            for k,(lo,hi,e) in enumerate(r['approx']):
                assert 1<=lo<=hi<=20 and 0<=e<=1.e-7
                if k==0:assert lo==hi==5
                if k==2:assert lo==2 and hi==3
            assert r['approx'][3]==r['approx'][4]
            assert set(r['methods'])==set(METHODS)
            for s in r['methods'].values():
                for k in ('norm','selection','vector'):
                    valid(s[k])
                assert len(s['rates'])==20 and all(9.99e-6<=a<=.010001 for a in s['rates'])
            assert len({s['norm'] for s in r['methods'].values()})==1


def combine(x):
    n=x.shape[0]
    assert x.shape==(n,2,5,2,WIDTH) and x.dtype==torch.float32
    g=torch.zeros((2,n*10,n*10),dtype=torch.float64)
    for b in range(0,WIDTH,32768):
        z=x[...,b:b+32768].double()
        flat=z.permute(3,0,1,2,4).reshape(2,n*10,-1)
        g.baddbmm_(flat,flat.mT)
    lengths=g.diagonal(dim1=1,dim2=2).sqrt()
    assert torch.isfinite(g).all() and lengths.min()>0
    angular=g[1]/lengths[1,:,None]/lengths[1,None,:]
    full=torch.cat((g,angular.unsqueeze(0))).view(3,n,2,5,n,2,5)
    avg=full.mean((2,5))
    diag=full.reshape(3,n*10,n*10).diagonal(dim1=1,dim2=2).reshape(3,n,2,5)
    within=2*(diag.mean(2)-avg.reshape(3,n*5,n*5).diagonal(dim1=1,dim2=2).reshape(3,n,5))
    assert torch.isfinite(within).all() and within.min()>=-1.e-14
    return dict(gram=avg.tolist(),within=within.tolist(),length=lengths.reshape(2,n,2,5).tolist())


def pack(home,tag,script,law):
    m=re.fullmatch('Shadow130(Pilot|Formal)(Base|Both)[a-z]',tag)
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
    assert rows('CLEAN_BOUNDS')==[['4096','512','262144']]*2
    assert len(rows('SHADOW_PAIRED'))==n*4 and len(rows('DOUBLE_METHODS'))==2
    assert len(rows('SHADOW_BEGIN'))==len(rows('SHADOW_END'))==2
    assert len(rows('POOL_PARENT'))==2 and all(x[1:5]==[ORIGIN,'84000','1680020','16515203072'] for x in rows('POOL_PARENT'))
    path=home/'training/target20/search'/tag
    seen,setups,files,meta=set(),{}, {},[]
    for i in range(n*2):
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
    assert setups[0][0]==setups[1][0] and len(files)==4*n
    x=torch.empty((n,2,5,2,WIDTH),dtype=torch.float32)
    rates=[]
    for base in range(n):
        i=base*2+1
        for r in (0,1):
            p,q=[meta[h][r]['windows'][0] for h in (i-1,i)]
            assert p['left']==q['left'] and p['energy']!=q['energy'] and p['data']!=q['data']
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
                rates.append(a['rates'])
    assert len(files)==5*n and {f.name for f in path.iterdir() if f.name.startswith(('pair-','window-'))}==set(files)
    return dict(tag=tag,part=part,n=n,methods=METHODS,initial=setups[0][0],launch=script,files=files,log=digest(log),
                terminal=digest(out),solver=VERSION,actor=ORIGIN,screen=CERT,law=law,counts=[[v['count'] for v in row] for row in meta],
                rates=torch.tensor(rates,dtype=torch.float64).reshape(n,2,5,20).tolist(),**combine(x))


if __name__=='__main__':
    torch.set_num_threads(4)
    report=pack(Path(sys.argv[1]),sys.argv[2],sys.argv[3],RAW)
    with open(sys.argv[4],'x') as f:
        json.dump(report,f,sort_keys=True,allow_nan=False,separators=(',',':'))
