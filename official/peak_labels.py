"""Audit training-only input assignments, force peaks and unmodified official flags."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from peak_capture import (BASE,DESIGN,RECORDER,VIEW,PATH,POLICY,BANK,KEYS,LANES,BLOCK,T,FIVE,digest,schedule)
from critical_clock import PIN
from capture import check_disjoint
from phase_stats import profile
from phase_check import hashed
from ease_check import verify_material
from case_card import value
from guard import execute,limits

COLLECT='7e4066f73b367d63bad4c12fc0f9bfdf7a2854c71298f8e84d160f7044374948'
TASKS=5
FIRST=80*LANES
TESTS=(8741,2454000,2454100,2454200,2454300)


def key(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def split(bank,root,plan):
    def part(i):
        j=i.flatten()
        return dict(state=bank['state'][j],cells=bank['cells'][j],info=bank['info'])
    check_disjoint(part(plan[:80]),part(plan[80:]))
    d=[]
    for t in TESTS:
        f=root/'fiveBanks'/str(t)/'bank.pt'
        a=torch.load(f,map_location='cpu',weights_only=True)
        check_disjoint(bank,a)
        d.append(digest(f))
    return d


def extract(r,t):
    length=r['length'].numpy()
    y=r['y'].numpy()
    assert length.min()>0 and length.max()<=T and not y[:,0].any()
    assert y.dtype==np.bool_ and y.shape==(len(length),6) and y[:,1:].any(-1).all()
    assert np.array_equal(y[:,5],length==T)
    # The training horizon is 350 actions. Safety precedes success, then timeout.
    flags=y[:,1:]
    def label(v):
        bad=v[:,0]|v[:,1]|v[:,2]
        return np.where(bad,1,np.where(v[:,3],0,2)).astype(np.int64)
    cat=label(flags)
    assert np.array_equal(cat==0,y[:,4]&~y[:,1:4].any(1))
    assert np.all((cat!=2)|y[:,5])
    z=r['samples'].numpy()
    p=profile(z,length,r['final'].numpy(),y[:,2])
    assert np.array_equal(z[:,-1]>50,r['final'].numpy()>50)
    codes=dict(any=p['peak']>50,run=p['run']>=2,contact=y[:,2],n=length,y=cat,task=t)
    assert not (codes['run']&~codes['any']).any()
    assert not (codes['contact']&~codes['any']).any()
    return codes,float(p['delta'].max())


def panel(c):
    d=[]
    for t in [-1,0,1,2,3,4]:
        z=(c['task']>=0) if t<0 else (c['task']==t)
        s=z&(c['y']==0)
        d.append(dict(task=t,n=z.sum(),steps=c['n'][z].sum(),success=s.sum(),safety=(c['y'][z]==1).sum(),
                      contact=c['contact'][z].sum(),timeout=(c['y'][z]==2).sum(),any=c['any'][z].sum(),
                      run=c['run'][z].sum(),hidden=c['any'][s].sum(),twice=c['run'][s].sum()))
    return d


def read(root,phase,ver,gpu):
    assert phase in ('pilot','formal') and gpu in ('0','1') and len(ver)==1 and ver.islower()
    m=phase+ver
    stamp='five-peak125'+m+'-8741'
    f=root/'peak125'/(m+'.pt')
    h=hashed(f)
    data=torch.load(f,weights_only=True,mmap=True,map_location='cpu')
    b=root/'target20/pool62/shared.pt'
    bank=torch.load(b,weights_only=True,map_location='cpu')
    assert data['collector']==COLLECT==digest(BASE/'peak_capture.py') and data['phase']==phase
    assert data['plan']==DESIGN==digest(BASE/'PEAK_LABEL_PLAN_CN.md') and digest(BASE/'phase_probe.py')==RECORDER
    assert data['bank']==BANK==digest(b) and data['view']==VIEW==digest(BASE/'phase_view.py')
    assert data['model']==POLICY==digest(root/PATH) and data['flags']==list(KEYS)
    assert data['ticks']==T and digest(BASE/'phase_stats.py')==PIN and digest(BASE/'five.py')==FIVE
    assert data['meter']['decimation']==4 and data['meter']['parts']==8 and abs(data['meter']['dt']-.00125)<1.e-9
    assert data['meter']['every']==0
    plan,seed=schedule(bank['cells'],phase)
    independent=split(bank,root,schedule(bank['cells'],'formal')[0])
    lines=Path(stamp+'.log').read_text(errors='replace').splitlines()
    assert all(lines.count(k)==1 for k in [f'MECH_SAVED {phase} {len(plan)} {h}',f'MECH_FINISH {stamp} {h}',f'EVAL_VERIFIED {stamp} {gpu}'])
    calls=[]
    samples=[]
    features=[]
    errors=[]
    noise=[]
    scale=data['rows'][0]['first'][1]
    for j,(u,v) in enumerate(zip(plan,data['rows'],strict=True)):
        assert v['draw']==seed+j and torch.equal(v['slots'],u)
        assert torch.equal(v['q'],bank['state'][u,13:22])
        assert torch.equal(v['cells'],bank['cells'][u])
        assert torch.equal(v['cells']%5,torch.arange(LANES)//BLOCK)
        verify_material(v['friction'])
        assert v['counters'].shape==(T,) and torch.all(v['counters']==32)
        x=v['x']
        assert x.shape==(LANES,294) and x.dtype==torch.float32 and torch.isfinite(x).all()
        loc,sd,eps,raw,cap=v['first']
        assert torch.equal(scale,sd) and sd.shape==(1,8) and (sd>0).all()
        assert loc.shape==eps.shape==raw.shape==(LANES,8)
        assert torch.allclose(cap,limits('cpu',.9),rtol=1e-6,atol=1e-7)
        assert torch.allclose(execute(loc+eps*sd,cap),raw,rtol=1e-6,atol=1.e-6)
        noise.append(v['noise'])
        calls.append(f"PEAK_BATCH {j} {seed+j} {len(v['samples'])} {v['y'].sum(0).tolist()}")
        r,e=extract(v,v['cells'].numpy()%5)
        features.append(x)
        samples.append(r)
        errors.append(e)
    assert len(set(noise))==len(plan) and calls==[l for l in lines if l.startswith('PEAK_BATCH ')]
    joined={k:np.concatenate([r[k] for r in samples]) for k in samples[0]}
    x=torch.cat(features)
    sets={'pilot':slice(None)} if phase=='pilot' else {'train':slice(None,FIRST),'test':slice(FIRST,None)}
    proof=dict(archive=h,log=digest(Path(stamp+'.log')),bank=BANK,policy=POLICY,network_features=key(x),
               input_id=key(plan),sd=scale.tolist(),schedule=noise,other=independent,collector=COLLECT,
               reader=digest(Path(__file__)),design=DESIGN,meter=data['meter'],max_error=max(errors),
               rows=len(plan),frames=sum(len(r['counters']) for r in data['rows']))
    summary={k:panel({n:z[s] for n,z in joined.items()}) for k,s in sets.items()}
    return x,joined,value(dict(phase=phase,version=ver,gpu=gpu,proof=proof,summary=summary))


if __name__=='__main__':
    torch.set_num_threads(2)
    _,_,report=read(Path(sys.argv[1]),*sys.argv[2:5])
    print(json.dumps(report,allow_nan=False,sort_keys=True))
