"""Score actual stored starts with a frozen training classifier. Never fit on benchmark inputs."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from state_risk import Risk,predict
from refresh_fit import signature
from critical_clock import BASE,digest,MODEL,value,load_data,masks,outcomes,STEPS

INPUTS='a59aa481c32c4ec0b143f09aa8481012ebebc522faa2dc839108267a3dbda7bb'
CLOCK='7b6e3b2716f3359f4d5eb63cf1261b60a78b91ac97cabd15da42ce60face8411'
RECORD='32b7b6f639dc40f00be7143f250ab6b64dae04c33e54f75cc9a81773d9e68636'
RISK='fe5fa99b8a58ddcb37dc50097852fa9b27c7c7b62b400e168dfc5afaec5fcf63'


def network(root,age):
    assert age in (98,100)
    receipt=BASE/'StepwiseGrowplainS86U4000.json'
    assert digest(receipt)==RECORD and digest(BASE/'state_risk.py')==RISK
    t=json.loads(receipt.read_bytes())
    assert t['age']==100000 and t['updates']==4000
    index=(age-98)//2
    fit=t['refresh'][index]['fit']
    at=(1+index)*64000
    path=root/'critical124'/f'risk-{at}.pt'
    h=digest(path)
    assert h==t['refresh'][index]['sha']
    d=torch.load(path,weights_only=True,map_location='cpu')
    assert d['summary']==fit and fit['at']==at and signature(d['model'])==fit['current']
    net=Risk(3)
    net.load_state_dict(d['model'])
    return net.eval(),h


def restore(root,gpu=0,ver='a'):
    p,rows,source=load_data(root)
    assert digest(BASE/'critical_clock.py')==CLOCK and digest(BASE/'critical_inputs.py')==INPUTS
    key='formal'+ver
    path=root/'critical124'/(key+'.pt')
    stem='five-critical124'+key+'-8741'
    h=digest(path)
    log=Path(stem+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert all(lines.count(k)==1 for k in [f'MECH_SAVED formal 40 {h}',f'MECH_FINISH {stem} {h}',f'EVAL_VERIFIED {stem} {gpu}'])
    d=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    assert (d['collector'],d['model'],d['phase'])==(INPUTS,MODEL,'formal')
    all_x=[]
    calls=[]
    for j,(v,r) in enumerate(zip(d['rows'],rows,strict=True)):
        assert all(v[k]==r[k] for k in ('bank','block','seed','draw','initial')),('inputs',j)
        assert all(torch.equal(v[k],r[k]) for k in ('friction','slots')),j
        assert torch.equal(v['mu'],r['mu'][r['length'].cumsum(0)-r['length']]),('mean',j)
        assert torch.equal(v['raw'],r['raw']),('command',j)
        all_x.append(v['x'])
        calls.append(f"INPUT_BATCH {j} {v['block']} {v['seed']-v['block']} {v['draw']} {v['initial']}")
    assert calls==[l for l in lines if l.startswith('INPUT_BATCH ')]
    x=torch.cat(all_x)
    assert x.dtype==torch.float32 and x.shape==(102400,294) and torch.isfinite(x).all()
    proof=dict(phase=source,input=h,log=digest(log),clock=CLOCK,collector=INPUTS,reader=digest(Path(__file__)),
               policy=MODEL,receipt=RECORD,first=len(rows),trials=len(x),features=hashlib.sha256(x.numpy().tobytes()).hexdigest())
    return p,x,proof


def groupmean(score,ids):
    assert score.shape==ids.shape and np.isfinite(score).all()
    return (np.bincount(ids,score)[ids]/np.bincount(ids)[ids])


def top(score,task,frac=.1):
    assert 0<frac<1 and task.shape==score.shape and np.isfinite(score).all()
    mask=np.zeros(len(score))
    for k in np.unique(task):
        i=np.flatnonzero(task==k)
        n=len(i)*frac
        x=score[i]
        k=int(np.ceil(n))-1
        cut=-np.partition(-x,k)[k]
        ties=x==cut
        u=(x>cut).astype(float)
        u[ties]=(n-u.sum())/ties.sum()
        mask[i]=u
    assert mask.min()>=0 and mask.max()<=1 and np.isclose(mask.sum(),frac*len(mask))
    return mask


def interval(take,defined,unknown):
    """Sharp extremes with fractional tie weights chosen before seeing outcomes."""
    assert not (defined&unknown).any()
    c=int(defined.sum())
    s=take[defined].sum()
    u=np.sort(take[unknown])
    if not c and not len(u):
        return [None,None]
    def curve(z):
        n=c+np.arange(len(u)+1)
        m=s+np.r_[0.,z.cumsum()]
        return m[n>0]/n[n>0]
    return [float(curve(u).min()),float(curve(u[::-1]).max())]


def report(take,p,h):
    y=outcomes(p,h)
    def pair(k):
        return [int(y[k].sum()),float(take[y[k]].sum())]
    return dict(**{k:pair(k) for k in ('force','sure','added','saved','retained','unknown')},
                failure=interval(take,y['sure'],y['unknown']),contact=interval(take,h,y['unknown']))


def panel(p,net,x):
    prob=predict(net,x).softmax(1)[:,1:].double().sum(1).numpy()
    score=groupmean(prob,p['unit'])
    take=top(score,p['bank']*5+p['task'])
    assert abs(take.sum()-10240)<1.e-6
    labels=masks(p)
    results={k:report(take,p,v) for k,v in labels.items()}
    groups=[]
    for i in range(5):
        m=p['task']==i
        b={k:z[m] for k,z in p.items()}
        assert np.isclose(take[m].sum(),2048)
        groups.append({k:report(take[m],b,labels[k][m]) for k in ('h1','h32','t16')})
    return dict(results=results,tasks=groups,n=int(len(score)),ids=int(np.unique(p['unit']).size),
                mass=float(take.sum()),score=hashlib.sha256(score.tobytes()).hexdigest(),
                same_input_range=float(np.max(np.abs(score-prob))))


def run(root):
    p,x,proof=restore(root)
    groups={}
    for age in (98,100):
        net,h=network(root,age)
        groups[str(age)]=dict(risk=h,**panel(p,net,x))
    return value(dict(proof=proof,groups=groups))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
