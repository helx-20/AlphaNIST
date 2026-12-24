"""Verify all pre-action rankings before evaluating the held-out fork head."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

from cycle_analysis import HEAD,paired
from cycle_rule import TIMES,REF,POP,MAX,FULL,lengths
from cycle_fit import PREFIX,read,short
from cycle_report import check,details
from fork_fit import PIN
from fork_head import load_frozen,merit
from freeze_report import POLICY,NETS,LAW,RISK,sha

CODE='069c917444e15a65c31c42905792d1551721d7268ff620be6f1f33b3d6990be8'


def rank(panel,tables,t):
    o=panel['order']
    a=panel['active']
    pre=panel['origin']
    p=panel['p']
    estimate=panel['estimate']
    y=panel['y']
    value=panel['v']
    assert a.dtype==torch.bool and o.dtype==torch.long
    assert a.shape==o.shape==pre.shape==p.shape==estimate.shape==value.shape==(FULL,)
    assert panel['x'].shape==(FULL,294) and y.shape==(FULL,2)
    assert torch.equal(o.sort().values,torch.arange(FULL))
    assert all(z.isfinite().all() for z in panel.values())
    assert ((p>=0)&(p<=1)).all() and pre.min()>0 and pre.max()<2.097
    assert y[:,0].min()>0 and y[:,1].min()>=1 and y[:,1].max()<=350
    assert torch.equal(lengths(tables[t],value,p),estimate)
    s=merit(y,pre)
    assert torch.allclose(s,panel['score'],rtol=2.e-12,atol=0.)
    eligible=o[2*REF:]
    eligible=eligible[a[eligible]].numpy()
    cap=min(len(eligible),MAX)
    w=pre.double().numpy()**2
    p=p.double().numpy()
    b=w*p*(1.-p)
    scores=[np.zeros_like(b),panel['score'].numpy(),b,b/np.maximum(8.,estimate.numpy())]
    src=[eligible[np.argsort(-z[eligible],kind='stable')[:cap]] for z in scores]
    ids=np.unique(np.concatenate(src))
    use=np.stack([np.isin(ids,z) for z in src],axis=1)
    dest=o[REF:REF+len(ids)].numpy()
    return len(eligible),ids,dest,use


def check_panel(row,info,tables,pilot):
    x,data,used=check(row,pilot)
    panel=info['panel']
    n,ids,dest,use=rank(panel,tables,row['at'])
    assert row['eligible']==n and info['age']==row['at']
    np.testing.assert_array_equal(used,use)
    for j,v in enumerate((ids,dest)):
        np.testing.assert_array_equal(v,data[:,j])
        np.testing.assert_array_equal(v,info[('src','dst')[j]].numpy())
    for k in ['x','p','estimate']:
        assert torch.equal(info[k],panel[k][ids])
    assert torch.equal(info['val'],panel['v'][ids])
    np.testing.assert_array_equal(data[:,3],panel['origin'][ids].numpy())
    np.testing.assert_array_equal(data[:,7],panel['estimate'][ids].numpy())
    if len(ids):
        pred=panel['y'][ids]
        sch=panel['score'][ids]
        assert torch.isfinite(sch).all()
        return x,np.c_[data,used,pred.numpy(),sch.numpy()]
    return x,np.empty((0,15))


def pred_summary(a):
    out={}
    for j,k in enumerate(HEAD):
        z=a[a[:,8+j].astype(bool)]
        d=z[:,4:6].mean(1)
        g=z[:,6]
        expected=z[:,3]**2*z[:,12]
        t=z[:,13]
        if len(z):
            out[k]=dict(n=len(z),time=float(d.mean()),forecast=float(t.mean()),
                        g=float(g.mean()),forecast_gain=float(expected.mean()),
                        median_time=float(np.median(d)),negative=int((g<0).sum()),
                        q90_time=float(np.quantile(d,.9)),
                        hit8=int((d<=8).sum()),last=int((d>128).sum()))
    return out

def review(jobs,centers,file,receipt,pilot):
    assert sha(centers)==PIN
    result=json.loads(receipt.read_bytes())
    center=torch.load(centers,map_location='cpu',weights_only=True)
    fitted=load_frozen(file,result['fit'],'cpu')
    assert (fitted['actor'],fitted['nets'],fitted['law'],fitted['risk'])==(POLICY,NETS,LAW,RISK)
    assert fitted['pin']==result['pin']==PIN
    refs={v['random'] for v in center['raw']}|{d['rng'] for d in result['rows']}
    assert len(refs)==160
    raw=[]
    groups={t:[] for t in TIMES}
    pair={t:[] for t in TIMES}
    records={t:[] for t in TIMES}
    errors=[]
    order=range(4200,4204) if pilot else range(4000,4064)
    for i in order:
        half='Pilot' if pilot else ('First' if i<4032 else 'Second')
        folder=jobs/('FzJudge'+half+'fz10')
        assert sha(folder/'freeze.sha')==CODE
        root=folder/PREFIX
        both=[]
        t=TIMES[i%4]
        for j in range(2):
            r,h=read(root,i,j,'judge')
            assert r['calibration']==PIN and r['material']==center['material'][j]
            assert r['head']==result['fit'] and r['random'] not in refs
            refs.add(r['random'])
            f=root/f'fit-{i}-{j}.pt'
            assert sha(f)==r['file']
            info=torch.load(f,map_location='cpu',weights_only=True)
            x,data=check_panel(r,info,center['tables'],pilot)
            errors.extend(a['full_relative'] for a in r['proof'])
            both.append(x)
            records[t].append(data)
            groups[t].append(r)
            raw.append(dict(index=i,rank=j,sha=h,file=r['file'],random=r['random']))
        pair[t].append(np.mean(both,0))
    assert len(raw)==2*len(order)
    xs=np.stack([pair[t] for t in TIMES])
    totals={str(t):details(groups[t],head=True) for t in TIMES}
    totals['all']=details([r for t in TIMES for r in groups[t]],head=True)
    pred={str(t):pred_summary(np.concatenate(records[t])) for t in TIMES}
    pred['all']=pred_summary(np.concatenate([x for t in TIMES for x in records[t]]))
    return dict(batches=len(order),pilot=pilot,source=CODE,version='fz10',policy=POLICY,risk=RISK,
                nets=NETS,table=LAW,fit=PIN,head=result['fit'],receipt=sha(receipt),
                fit_summary=short(center),raw=raw,desc=totals,pred=pred,
                max_error=max(errors) if pilot else None,
                statistics=None if pilot else paired(xs,head=True))


if __name__=='__main__':
    torch.set_num_threads(2)
    jobs,centers,file,receipt=map(Path,sys.argv[1:5])
    assert sys.argv[5] in ('pilot','formal')
    r=review(jobs,centers,file,receipt,sys.argv[5]=='pilot')
    print(json.dumps(r,sort_keys=True,indent=1,allow_nan=False))
