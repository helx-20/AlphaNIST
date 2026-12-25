"""Out-of-sample calibration, reranking coverage, and the effect of CPU execution alone."""
from collections import Counter
import torch
from refit_panels import iterate,price_count,NAMES,AGES
from refit_head import PRICE,scores

NOMINATIONS=('old_gpu','old_cpu','refit_cpu')
COMPONENTS=('weighted_suffix','duration','net')
SUBSETS=('union','price','random')


def vector(y,w):
    assert y.shape==(len(w),2) and torch.isfinite(y).all()
    h=y[:,0]*w.square()
    d=y[:,1]
    return torch.stack([h,d,h-PRICE*d],1)


def stats(actual,pred):
    assert actual.shape==pred.shape and actual.size(1)==3
    def means(ii):
        if not len(ii):
            return dict(n=0)
        x=actual[ii].mean(0)
        y=pred[ii].mean(0)
        return dict(n=len(ii),observed=x.tolist(),prediction=y.tolist(),
                    ratios=[float(b/a) if a>0 else None for a,b in zip(x[:2],y[:2],strict=True)])
    order=pred[:,2].argsort(descending=True,stable=True)
    result=means(order)
    bins=[means(i) for i in order.tensor_split(5)]
    result['descending']=bins
    if bins[-1]['n']:
        result['spread']=bins[0]['observed'][2]-bins[-1]['observed'][2]
    return result


def summarize(rows):
    data=torch.cat(rows)
    assert data.ndim==3 and data.shape[1:]==(4,3)
    return dict((name,stats(data[:,0],data[:,i+1])) for i,name in enumerate(NOMINATIONS))


def evaluate(jobs,old,partial,docs,small=False):
    out={}
    tables={}
    history={}
    for k,name in enumerate(NAMES):
        history[k]={}
        for age in AGES[k]:
            history[k][age]=({key:[] for key in SUBSETS[:2+k]},
                             {key:Counter() for key in NOMINATIONS})
    for k,i,j,r,f,(y,w,mask,rand,orig,pred,pool,chosen) in iterate(jobs,docs,True,small):
        a=r['at']
        pack,count=history[k][a]
        p=f['panel']
        s=f['src']
        age=torch.full((len(p['v']),),a)
        cpu,z=scores(old,partial,p['x'],p['v'],age,p['origin'])
        lists=(orig,z[:,0],z[:,1])
        for key,item in zip(NOMINATIONS,lists,strict=True):
            count[key].update(price_count(pool,item,chosen,s))
            count[key].update(cards=1,pool=len(pool))
        data=torch.stack([vector(v,w) for v in (y,pred[s],cpu[s,0],cpu[s,1])],dim=1)
        for jz in range(3):
            torch.testing.assert_close(data[:,1+jz,2],lists[jz][s],atol=3.e-10,rtol=3.e-12)
        pack['union'].append(data)
        pack['price'].append(data[mask])
        if k:
            pack['random'].append(data[rand])
    for k,name in enumerate(NAMES):
        out[name]={}
        tables[name]={}
        for a in AGES[k]:
            pack,count=history[k][a]
            stats_by_key={key:summarize(v) for key,v in pack.items()}
            for key,jobs_seen in count.items():
                assert jobs_seen['cap']==jobs_seen['used']+jobs_seen['blocked']
                assert jobs_seen['missing']+jobs_seen['overlap']<=jobs_seen['used']
                assert jobs_seen['cards']==(1+k)*(2 if small else 32)
            base=count['old_gpu']
            assert base['missing']==0 and base['overlap']==base['used']==stats_by_key['price']['old_gpu']['n']
            if k:
                assert base['cap']==stats_by_key['random']['old_gpu']['n']
            out[name][str(a)]=stats_by_key
            tables[name][str(a)]={key:dict(v) for key,v in count.items()}
    return dict(fields=COMPONENTS,head=NOMINATIONS,rank=tables,holdout=out)
