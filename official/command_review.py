"""Audit paired feedback and logged-command trajectories before forming conditional repeat rates."""
from pathlib import Path
import hashlib,sys,json
import numpy as np
import torch
from guard import execute,limits
from case_card import value
from command_path import (PINS,ENGINE,BASE,KEYS,MODEL,GPU,INITIAL,LANES,BLOCK,COLS,AUX,
                          digest,ORIGINAL,timings)
from clock_review import bank as clock_bank,BOOT,CHECK,SEEDS,MODES
from clock_pairs import result
from command_stats import analyze
from case_original import classify
from pose_check import metrics,safety
from tape_check import seq

LIB='ba7877bfe84daef89825070143bf96d39548aad3c67bfd6146714cff88566a67'
CAPTURE='728fe83eea1a4b318363c2f162acba971bfa00aced861067223f353ae21bf12a'
AUDIT='a4dbf27ade0f395b78dcbb9f5c84fbcd77ad4ad50f60b151d061ee7b75c49405'


def bank(root,bid,arm,rep,ver):
    phase=f'f{bid}'
    gpu=GPU[bid]
    assert 0<=bid<5 and arm in ("c","o") and rep in ('1','2')
    board='NVIDIA GeForce RTX 4090 D'
    key=phase+arm+rep+ver
    log=Path(f'five-cmd120{key}-8741.log')
    file=root/'case120cmd'/(key+'.pt')
    name=log.stem
    lines=log.read_text(errors='replace').splitlines()
    with file.open('rb') as h:
        checksum=hashlib.file_digest(h,'sha256').hexdigest()
    for line in [f'EVAL_VERIFIED {name} {gpu}',f'MECH_FINISH {name} {checksum}',
                 f'MECH_SAVED {phase} {8} {checksum}']:
        assert lines.count(line)==1
    w=torch.load(file,mmap=True,map_location='cpu',weights_only=True)
    assert w['collector']==CAPTURE and w['model']==MODEL and w['pins']==PINS
    assert [w[x] for x in ('phase','arm','rep','ver')]==[phase,arm,rep,ver]
    assert [w[x] for x in ('initial','flags','cols','aux')]==list(map(list,(INITIAL,KEYS,COLS,AUX)))
    assert len(w['rows'])==8
    assert w['ordinal']==gpu and w['device']==board
    assert len([s for s in lines if s.startswith('MECH_DEVICE '+board+',')])==1
    eng=w['engine']
    assert eng['engine']==ENGINE and (False,False)==(eng['solver'],eng['skip'])
    assert eng['solver_dt']==.00125 and eng['period']==timings('a')[0] and eng['decimation']==MODES['a']
    assert eng['sort'] is False and (eng['capacity'],eng['rigid'])==(90000000,5000000)
    assert [x for x in lines if x.startswith('SOLVE_CONTACTS ')]==['SOLVE_CONTACTS 5000000 90000000 0']*2
    assert len([x for x in lines if x.startswith('SOLVE_ENGINE ')])==2
    bit=eng['bit']
    assert bit>0 and bit&(bit-1)==0 and len(eng['mask'])==2
    assert all(bool(m&bit)==eng['skip'] for m in eng['mask'])
    expected=[]
    ticks=[]
    for j,r in enumerate(w['rows'],8*bid):
        assert r['j']==j and r['draw']==121600+j
        assert r['calls']==timings('a')[1]
        ticks.append('CONTACT_TICKS '+' '.join(map(str,[j]+r['calls'])))
        b=SEEDS[j//8]
        expected.append(f"SOLVE_BATCH {j} {b} {j%8} {len(r['path'])} {r['y'].sum(0).tolist()}")
    assert [s for s in lines if s.startswith('CONTACT_TICKS ')]==ticks
    assert [s for s in lines if s.startswith('SOLVE_BATCH ')]==expected
    assert len(set(s for s in lines if s.startswith('SOLVE_ENGINE ')))==1
    return w['rows'],dict(reference=w["reference"],source=checksum,log=digest(log),engine=eng,device=board,ordinal=gpu,seed=SEEDS[bid])


def verify(mode,v,source):
    assert mode in 'co' and len(mode)==1
    for k in ('draw','bank','j','noise','block','seed'):
        assert v[k]==source[k]
    for k in ('q','bound','friction','scale','slots','limit'):
        assert torch.equal(v[k],source[k])
    expected=('start','path','aux','length','mu','eps','scale','raw','bound','y')
    start,x,aux,n,mu,eps,sd,first,cap,y=[v[k].numpy() for k in expected]
    base=source['length'].numpy()
    assert n.shape==base.shape==(LANES,) and start.shape==(LANES,len(INITIAL))
    assert x.shape==(n.sum(),len(COLS)) and aux.shape==(n.sum(),len(AUX))
    assert mu.shape==eps.shape==(n.sum(),8) and first.shape==(LANES,8)
    assert sd.shape==(8,) and (sd>0).all()
    assert all(a.dtype==np.float32 and np.isfinite(a).all() for a in (start,x,aux,mu,eps,sd,first,cap))
    assert y.shape==(LANES,6) and y.dtype==np.bool_ and not y[:,0].any()
    codes=classify(y[:,1:],n)
    np.testing.assert_allclose(cap,limits('cpu',.9).numpy(),rtol=2.e-7,atol=0)
    begin=n.cumsum()-n
    common=np.minimum(base,n)
    a,b=seq(base.cumsum()-base,common),seq(begin,common)
    np.testing.assert_array_equal(eps[b],source['eps'].numpy()[a])
    cmd=execute(v['mu']+v['eps']*v['scale'],v['bound']).numpy()
    np.testing.assert_allclose(cmd[begin],first,atol=3.e-6,rtol=1.e-6)
    c=source['aux'].numpy()[a,7:]
    if mode=='o':
        np.testing.assert_array_equal(aux[b,7:],c)
        cmd[b]=c
    else:
        np.testing.assert_array_equal(aux[begin,7:],first)
    np.testing.assert_allclose(aux[:,7:],cmd,atol=3.e-6,rtol=1.e-6)
    assert (np.abs(aux[:,7:14])<=cap).all()
    bit=np.column_stack([(np.abs(aux[:,:7])>1).any(1),safety(x,metrics(x))])
    np.testing.assert_array_equal(bit[n.cumsum()-1],y[:,1:5])
    assert int(bit.any(1).sum())==int(y[:,1:5].any(1).sum())
    assert np.array_equal(x[begin,7]>50,(codes==1)&(n==1))
    first_delta=int(np.any(first!=source['raw'].numpy(),axis=1).sum())
    assert first_delta==v['first_delta']
    diff=(aux[b,7:]!=c).any(1)
    t=common.cumsum()-1
    force=source['y'].numpy()[:,2]
    matching=np.add.reduceat(diff,t+1-common)==0
    return dict(common=len(a),changed=int(diff.sum()),first_actor=first_delta,initial=v['initial']==source['initial'],
                identical_prefix=int(matching.sum()),same_on_force=int((matching&force).sum()))


def check(root,versions):
    assert digest(BASE/'clock_path.py')==ORIGINAL and digest(BASE/'command_path.py')==CAPTURE
    assert digest(BASE/'clock_review.py')==AUDIT and digest(BASE/'command_stats.py')==LIB
    assert digest(BASE/'rapid_stats.py')==BOOT and digest(BASE/'ease_check.py')==CHECK
    assert all(digest(BASE/k)==v for k,v in PINS.items())
    prior=BASE/'clockFull120.json'
    old=json.loads(prior.read_bytes())
    assert old['version']=='aaaaa' and old['model']==MODEL and old['collector']==ORIGINAL
    assert old['review']==AUDIT and len(versions)==5 and versions.isalpha() and versions.islower()
    parts=[]
    unit=[]
    layer=[]
    rows={m:[[],[]] for m in 'aco'}
    summary=[]
    for j,v in enumerate(versions):
        for r in '12':
            pack={}
            tapes={}
            src,p=clock_bank(root,j,'a',r,'a')
            assert value(p)==old['records']['a'+r]['parts'][j]
            for m in 'co':
                tapes[m],pack[m]=bank(root,j,m,r,v)
                assert pack[m]['reference']==p['source'] and pack[m]['engine']==p['engine']
            tapes['a']=src
            parts.append(dict(rep=r,bank=j,control=pack))
            for i,a in enumerate(src):
                meta={m:verify(m,tapes[m][i],a) for m in 'co'}
                summary.append(dict(j=a['j'],rep=r,checks=meta))
                for m in 'aco':
                    x=tapes[m][i]
                    n=x['length'].numpy()
                    c=result(x['y'].numpy(),n)
                    rows[m][int(r)-1].append(np.column_stack((n,c)))
                if r=='1':
                    unit.append(100000*j+a['slots'].numpy().astype(np.int64))
                    layer.append(5*j+np.arange(LANES)//BLOCK)
                    assert len(unit)==j*8+i+1
                else:
                    np.testing.assert_array_equal(unit[j*8+i],100000*j+a['slots'].numpy())
    data={}
    for m,z in rows.items():
        merged=np.stack([np.concatenate(x) for x in z],axis=1)
        assert merged.shape==(102400,2,2)
        data[m]=(merged[:,:,0],merged[:,:,1])
    res=analyze(data,np.concatenate(unit),np.concatenate(layer))
    assert res['meta']['units']==37530 and res['n']==102400
    assert len(summary)==80 and not any(s['checks']['o']['changed'] for s in summary)
    counts={m:{k:sum(int(z['checks'][m][k]) for z in summary) for k in summary[0]['checks'][m]} for m in 'co'}
    return value(dict(version=versions,model=MODEL,source=digest(prior),collector=CAPTURE,review=digest(Path(__file__)),
                      records=parts,batches=summary,counts=counts,result=res,lib=LIB,boot=BOOT))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(check(Path(sys.argv[1]),sys.argv[2]),sort_keys=True,separators=(',',':'),allow_nan=False))
