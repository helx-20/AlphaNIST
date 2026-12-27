"""Read only the two reserved sets, after checking a sealed choice. No simulator or policy update."""
from pathlib import Path
import sys,os
import numpy as np
import torch
from sensitivity_fit import setup
from sensitivity_read import ACT,PLAN,SOURCE,WIDTH,PARTS,digest,receipt
from sensitivity_model import predict,batch_index,from_shard,basis,distributions
from sensitivity_select import approved,evaluate_card

RULES=('action','risk','random')
FIELDS=('n','fail','w','wfail','g','old','wg','start','middle','late')
PICK=('n','length','gain','direct')
LIMIT=40
STAGES=tuple(range(8,129,8))


def draw(n,seed):
    """Tie breaking and phase are independent of observations, actions and terminations."""
    assert n>0 and n%8==0
    rng=np.random.default_rng(seed+88000000)
    return rng.permutation(n)%8,[rng.permutation(n) for _ in STAGES]


def choose(length,phase,orders,b2,original,limit=LIMIT):
    """Each rule observes at most one row per live original per wave, with separate retirement."""
    n=len(length)
    assert phase.shape==(n,) and len(orders)==len(STAGES)
    assert np.all((phase>=0)&(phase<8)) and limit>=1
    assert b2.shape==original.shape==(int(length.sum()),)
    assert np.isfinite(b2).all() and np.isfinite(original).all() and np.all(b2>=0.)
    start=np.cumsum(length)-length
    active={r:np.ones(n,dtype=bool) for r in RULES}
    out={r:[] for r in RULES}
    for tick,order in zip(STAGES,orders,strict=True):
        t=tick+phase
        eligible=(length>t)&(t<=128)
        for rule in RULES:
            c=order[eligible[order]&active[rule][order]]
            if rule!='random':
                j=start[c]+t[c]
                score=(b2 if rule=='action' else original)[j]
                c=c[np.argsort(-score,kind='stable')]
            ids=c[:limit]
            active[rule][ids]=False
            out[rule].append((ids,t[ids]))
    return {r:tuple(np.concatenate(x) for x in zip(*lists,strict=True)) for r,lists in out.items()}


def window(length,failed,ids,at,h,g,pred,energy):
    start=length.cumsum()-length
    left=length[ids]-at
    j=start[ids]+at
    assert (left>0).all() and len(ids)==len(set(ids.tolist())) and (at>=8).all() and (at<=128).all()
    delta=np.arange(8)[None,:]
    valid=delta<left[:,None]
    k=j[:,None]+np.where(valid,delta,0)
    hh=(h[k]*valid).sum(1)
    direct=2.*(pred[j]-failed[ids])*hh-hh**2
    gain=(g[k]*valid).sum(1)
    hh2=(h[k]**2*valid).sum(1)
    steps=valid.sum(1)
    assert np.all(steps==np.minimum(left,8))
    return dict(n=len(ids),length=int(left.sum()),gain=float(gain.sum()),direct=float(direct.sum()),
                windows=int(steps.sum()),fail=int(failed[ids].sum()),time=int(at.sum()),
                forecast=float(energy[j].sum()),actual_h2=float(hh2.sum()),power=float((hh**2).sum()),
                direct_residual=float(((pred[j]-failed[ids]-hh)**2).sum()),
                state_residual=float(((pred[j]-failed[ids])**2).sum()))


def account(length,failed,weight,task,risk,pred,h,b2,seed,limit=LIMIT):
    n=len(length); rows=int(length.sum())
    assert length.dtype==np.int64 and (length>0).all() and (length<=350).all()
    assert task.shape==weight.shape==failed.shape==(n,) and (weight>0.).all()
    assert np.all((task>=0)&(task<5)) and np.all((failed==0)|(failed==1))
    for v in (risk,pred,h,b2):
        assert v.dtype==np.float64 and v.shape==(rows,) and np.isfinite(v).all()
    assert (risk>=0.).all() and (pred>=0.).all() and (risk<=1.).all() and (pred<=1.).all()
    start=length.cumsum()-length
    phase,orders=draw(n,seed)
    selected=choose(length,phase,orders,b2,risk*(1.-risk),limit)
    # Only now use the outcome or any post-selection data.
    fail=failed.repeat(length)
    t=np.arange(rows)-start.repeat(length)
    g=2.*(pred-fail)*h-h*h
    g_old=2.*(risk-fail)*h-h*h
    aggregate=lambda data:np.add.reduceat(data,start)
    outcome=aggregate(g)
    out=dict(n=n,steps=rows,fail=int(failed.sum()),w=float(weight.sum()),wfail=float((weight*failed).sum()),
             g=float(outcome.sum()),old=float(g_old.sum()),wg=float((weight*outcome).sum()),
             start=float(g[t<8].sum()),middle=float(g[(t>=8)&(t<136)].sum()),late=float(g[t>=136].sum()),
             state=float(((pred-fail)**2).sum()),raw_loss=float(((risk-fail)**2).sum()),
             power=float((h*h).sum()),forecast=float(b2.sum()),sum_h=float(h.sum()),
             globalH=float((2.*(pred[start]-failed)*aggregate(h)-aggregate(h)**2).sum()))
    assert np.isclose(out['g'],out['start']+out['middle']+out['late'],rtol=1.e-11,atol=1.e-11)
    out['task']=[]
    for k in range(5):
        eligible=task==k
        out['task'].append([int(eligible.sum()),int(failed[eligible].sum()),float(outcome[eligible].sum())])
    for name,(ids,at) in selected.items():
        out[name]=window(length,failed,ids,at,h,g,pred,b2)
        assert np.isclose(out[name]['direct'],out[name]['state_residual']-out[name]['direct_residual'],
                          atol=1.e-10,rtol=1.e-10)
    chosen={k:start[ids]+at for k,(ids,at) in selected.items()}
    out['matches']=[len(np.intersect1d(chosen['action'],chosen[r])) for r in RULES[1:]]
    return out


@torch.no_grad()
def validate(w,root,base,law,part,seal,dev):
    assert part in ('hold','check')
    out,stats,models=approved(w,seal,dev)
    ix,stamp=batch_index(w,part)
    name=out['choice']['name']
    assert stamp not in out['indices'].values()
    cdf=distributions(root,law,dev)
    rows=[]
    for j,rec in enumerate(ix['records']):
        item=from_shard(base,part,rec,dev,cdf)
        x,p,pred,e=evaluate_card(item,stats,models[:2])
        beta=predict(models[2],x,p.float()).double()*out['choice']['factor']
        h=(beta*basis(e,models[-1].width)).sum(1)
        energy=beta.square().sum(1)
        args=[item['length'],item['fail'].double(),item['weight'].double(),item['task'],p,pred,h,energy]
        data=account(*(a.cpu().numpy() for a in args),rec['seed'])
        data.update(i=rec['i'],rank=rec['rank'],raw=rec['raw'])
        rows.append(data)
        if j%16==15:
            print('HOLDOUT_INPUT',part,j+1,flush=True)
    assert sum(a['n'] for a in rows)==ix['n']==128*WIDTH
    assert sum(a['steps'] for a in rows)==ix['rows'] and sum(a['fail'] for a in rows)==sum(ix['totals'][1:])
    info=dict(part=part,policy=ACT,source=SOURCE,plan=PLAN,input=stamp,model=name,choice=seal,
              bundle=out['bundle'],operator=digest(Path(__file__)),rows=rows)
    f=w/f'sensitivity{part.capitalize()}88r2.json'
    print('ACCOUNTED',part,receipt(f,info),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    assert len(sys.argv)==6
    dev=torch.device('cuda:0')
    setup(dev,887711)
    validate(Path.cwd(),*(Path(x) for x in sys.argv[1:4]),sys.argv[4],sys.argv[5],dev)
