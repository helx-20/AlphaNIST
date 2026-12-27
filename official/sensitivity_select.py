"""Choose a single, scaled action head on the third split. The two holdouts are never opened here."""
from pathlib import Path
import os,json,sys
import torch
from sensitivity_read import PLAN,SOURCE,digest,receipt,load,WIDTH
from sensitivity_model import (batch_index,checking,MODELS,network,from_shard,distributions,
                               standardized,risk,predict,basis,pairs)
from sensitivity_fit import (FITTING,STAGES,SET,setup,scaler,fitdata,read_weights,version)

BUNDLE=SET+'Sealed.pt'
CHOICE='sensitivityChoice88.json'


def names():
    return [f'{g}{w}' for g,w in MODELS]


def evaluate_card(item,stats,state):
    a=item['data']
    x=standardized(a[:,:161],item['age'],item['task'][item['lane']],stats)
    p=risk(a)
    pred=.5*(predict(state[0],x,p)+predict(state[1],x,p))
    return x,p.double(),pred.double(),a[:,161:].double()


def slopes(logs):
    """Add validation numerators, fit one clipped scalar per head, break exact ties by listed order."""
    s=torch.tensor(logs,dtype=torch.double)
    assert s.ndim==3 and s.size(1)==6 and s.size(2)==2 and s.isfinite().all()
    xy,xx=s.sum(0).T
    assert (xx>=0.).all() and ((xx>0.)|(xy==0.)).all()
    c=torch.where(xx>0.,xy/xx,torch.zeros_like(xy)).clamp(0.,2.)
    gain=c*(2.*xy-c*xx)
    assert gain.isfinite().all()
    k=int(gain.argmax())
    return dict(chosen=k,name=names()[k],factor=c[k].item(),list=names(),
                scales=c.tolist(),gain=gain.tolist(),cross=xy.tolist(),power=xx.tolist())


@torch.no_grad()
def select(w,root,base,law,dev):
    ix,stamps,stamp=fitdata(w)
    ix['select'],select_sha=batch_index(w,'select')
    checking(ix,{**stamps,'select':select_sha})
    stats,scale=scaler(w,dev,ix)
    assert scale==stamp
    cdf=distributions(root,law,dev)
    weights={};meta={}
    for name in STAGES:
        weights[name],meta[name]=read_weights(w,name,stamps,stamp)
    state=[network(weights[part],1,dev) for part in FITTING]
    nets=[network(weights[name],k,dev) for name,(_,k) in zip(names(),MODELS,strict=True)]
    totals=[];controls=[]
    ij=pairs(dev)
    for j,rec in enumerate(ix['select']['records']):
        item=from_shard(base,'select',rec,dev,cdf)
        x,p,pred,e=evaluate_card(item,stats,state)
        fail=item['fail'].double()[item['lane']]
        diff=pred-fail
        phi=basis(e,44,ij)
        controls.append([float(diff.square().sum()),float((p-fail).square().sum())])
        s=[]
        for h in nets:
            beta=predict(h,x,p.float()).double()
            a=(beta*phi[:,:h.width]).sum(1)
            s.append(torch.stack(((a*diff).sum(),a.square().sum())))
        totals.append(torch.stack(s).tolist())
        if j%16==15:
            print('SELECTION_INPUT',j+1,flush=True)
    choice=slopes(totals)
    k=choice['chosen']
    control=torch.tensor(controls,dtype=torch.double).sum(0)/ix['select']['rows']
    out=dict(indices={**stamps,'select':select_sha},version=version(),scale=stamp,choice=choice,
             state_loss=control.tolist(),observations=ix['select']['rows'],episodes=ix['select']['n'],
             validation=totals,models=meta,selection=digest(Path(__file__)))
    payload=dict(choice=choice,stats=stats.cpu(),models=[weights[a] for a in (*FITTING,choice['name'])],
                 indices=out['indices'],version=version())
    file=w/BUNDLE
    if file.exists():
        prev=torch.load(file,weights_only=True,map_location='cpu')
        assert prev.keys()==payload.keys() and torch.equal(prev['stats'],payload['stats'])
        assert all(prev[key]==payload[key] for key in ('choice','indices','version'))
        for a,b in zip(prev['models'],payload['models'],strict=True):
            assert a.keys()==b.keys() and all(torch.equal(a[t],b[t]) for t in a)
    else:
        with file.open('xb') as f:
            torch.save(payload,f)
    out['bundle']=digest(file)
    sha=receipt(w/CHOICE,out)
    approved(w,sha,'cpu')
    print('PICK',names()[k],choice['factor'],choice['gain'],flush=True)
    print('SEALED',sha,out['bundle'],flush=True)


def approved(w,sha,dev):
    doc=w/CHOICE
    assert digest(doc)==sha
    out=json.loads(doc.read_bytes())
    assert out['version']==version() and out['selection']==digest(Path(__file__))
    assert set(out['indices'])=={'first','second','select'} and len(out['validation'])==128
    assert out['episodes']==128*WIDTH
    a=slopes(out['validation'])
    assert a==out['choice']
    d=load(w/BUNDLE,out['bundle'])
    assert (a,d['version'],d['indices'])==(d['choice'],out['version'],out['indices'])
    assert tuple(d['stats'].shape)==(2,224) and (d['stats'][1]>0).all() and d['stats'].isfinite().all()
    k=MODELS[a['chosen']][1]
    networks=[network(params,m,dev) for params,m in zip(d['models'],(1,1,k),strict=True)]
    return out,d['stats'].to(dev),networks


if __name__=='__main__':
    os.umask(0o077)
    assert len(sys.argv)==4
    dev=torch.device('cuda:0')
    setup(dev,885511)
    select(Path.cwd(),*(Path(x) for x in sys.argv[1:]),dev)
