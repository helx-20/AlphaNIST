"""Read only the two original *training* legs and their audited receipts."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from dense_bag import REPEATS,N,signature,tally,probability
from state_risk import digest,load
from target_training import fingerprint

RECEIPTS={80:'db17ca0e3d8fbc2ec5a28dbddf785390b87e07a49324130d864ad2716d4e3f2b',
          84:'9f50388a4af6797b032736a2b7630a252c7f4477cde94b34b67211c554332f7b'}
BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'


def collect(root,k):
    path=Path(f'reachgrowplain{k}.json')
    assert digest(path)==RECEIPTS[k]
    rec=json.loads(path.read_bytes())
    assert rec['age']==k*1000 and rec['source']=='growplain' and rec['bank']==BANK
    base=root/'target20'/'search'/rec['job']
    old=None
    hits=np.zeros((N,9),np.int64)
    for s,h in zip(rec['seeds'],rec['records'],strict=True):
        src=base/f'control-{s}.pt'
        assert digest(src)==h
        item=load(src)
        assert item['mode']=='control' and item['seed']==s and item['bank']==BANK
        v=item['slots']
        assert list(v['fields'])[:4]==['steps','completed','failed','safety']
        c=v['counts']
        assert c.shape==(3,N,8) and not c[[0,2]].any() and c.min()>=0
        assert c[1,:,0].sum()==524288000 and torch.all(c[1,:,1]>=c[1,:,2])
        cells=v['cells'].numpy().copy()
        assert old is None or np.array_equal(cells,old)
        old=cells
        hits[:,:8]+=c[1].numpy().astype(np.int64)
        hits[:,8]+=item['draws'].numpy().astype(np.int64)
        del item,v,c
    src=base/'risk-128000.pt'
    assert digest(src)==rec['risk']
    r=load(src)['scores']
    assert fingerprint([r])==rec['scores']
    return rec,cells,hits,r.numpy()


def describe(t,k,m,p,q):
    ids=t==k
    a,b=p[ids],q[ids]
    return dict(slots=int(ids.sum()),copies=int(m[ids].sum()),max_copies=int(m[ids].max()),
                increased=int((m[ids]>1).sum()),target=float(a.sum()),sampled=float(b.sum()),
                eff_target=float(a.sum()**2/(a@a)),eff_sampled=float(b.sum()**2/(b@b)))


def prior(k,t,train,hold):
    ids=np.flatnonzero(t==k)
    n,f=train[:,1:3].T
    nh,fh=hold[:,1:3].T
    obs=nh>0
    prob=fh/np.maximum(1,nh)
    before=f/np.maximum(1,n)
    first=ids[np.argsort(-before[ids],kind='stable')[:len(ids)//10]]
    choices={'base':np.ones_like(t),**{tag:tally(t,n,f,extra) for tag,extra in REPEATS.items()}}
    rows={}
    for name,m in choices.items():
        mass=m[ids]/m[ids].sum()
        good=obs[ids]
        rows[name]=dict(observed=float(mass[good].sum()),
                        failure=float((mass*prob[ids]).sum()/mass[good].sum()))
    return dict(slots=len(ids),missing=int((~obs[ids]).sum()),draws=int(hold[ids,8].sum()),
                selected=len(first),selected_draws=int(hold[first,8].sum()),
                completion_share=float(nh[first].sum()/nh[ids].sum()),
                selected_raw_failure_share=float(fh[first].sum()/fh[ids].sum()),
                balanced_coverage=float(prob[first].sum()/prob[ids].sum()),laws=rows)


def build(root):
    a,t,old,_=collect(root,80)
    b,c,recent,risk=collect(root,84)
    assert b['previous']==a['actor'] and np.array_equal(t,c)
    tasks=t%5
    n,f=(old+recent)[:,1:3].T
    info=dict(inputs=RECEIPTS,training=[a['job'],b['job']],actor=b['actor'],bank=BANK,
              table=b['table'],cells=signature(t),scores=b['scores'])
    summary=dict(info=info,labels=dict(failed=int(f.sum()),complete=int(n.sum()),
                    mixed=int(((f>0)&(f<n)).sum()),rare=int((n<2).sum())),
                 earlier=[prior(k,tasks,old,recent) for k in range(5)],bags={})
    for tag,extra in REPEATS.items():
        m=tally(tasks,n,f,extra)
        p,q=[torch.from_numpy(z) for z in probability(tasks,risk,m)]
        assert float((p/q).max())*4/3<2.8
        item=dict(**info,extra=extra,tag=tag,array=signature(m),origin_table=b['table'])
        item.update(table=fingerprint([p,q]),ratio=fingerprint([(p/q).float()]))
        fn=Path(f'dense97{tag}.json')
        save(fn,dict(item,copies=m.tolist()),False)
        summary['bags'][tag]=dict(**item,file=digest(fn),by_task=[
            describe(tasks,k,m,p.numpy(),q.numpy()) for k in range(5)])
    save(Path('dense97design.json'),summary,True)
    return summary


def save(dest,item,pretty):
    body=json.dumps(item,sort_keys=True,allow_nan=False,
                    **({'indent':2} if pretty else {'separators':(',',':')}))+'\n'
    if not dest.exists():
        with dest.open('x') as f:
            f.write(body)
    assert dest.read_text()==body


if __name__=='__main__':
    torch.set_num_threads(2)
    result=build(Path(sys.argv[1]))
    print(result['labels'])
    for k,v in enumerate(result['earlier']):
        print(k,v['missing'],v['selected_draws']/v['draws'],v['balanced_coverage'],
              [p['failure'] for p in v['laws'].values()])
    for tag,s in result['bags'].items():
        print(tag,s['file'],[round(v['eff_target']) for v in s['by_task']])
