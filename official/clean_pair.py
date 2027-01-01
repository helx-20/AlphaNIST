"""Pair two clean panels on trial positions and cluster repeats within bank and task."""
import argparse
import json
from pathlib import Path
import numpy as np
from clean_panel import panel,parse,TASKS,SEEDS,digest

LABELS=['success','force','other_safety','timeout']
COUNT=102400


def classes(flags):
    bad,force,out,s,t=flags.T.astype(bool)
    ok=s&~(bad|force|out)
    late=t&~(ok|bad|force|out)
    mask=np.stack((ok,force,(bad|out)&~force,late),1)
    assert (mask.sum(1)==1).all()
    return mask.argmax(1)


def compare(left,right,records):
    assert len(left)==len(right)==len(records)==5
    cells=[]
    start=[]
    changed=[]
    cross=[]
    for k,(a,b,pair) in enumerate(zip(left,right,records,strict=True)):
        sa,ids,y=a
        sb,ix,z=b
        assert sa['seed']==sb['seed']==SEEDS[k+1]
        assert sa['redrawn']==sb['redrawn'] and np.array_equal(ids,ix)
        start.append([i for i,(u,v) in enumerate(zip(sa['inputs'],sb['inputs'],strict=True)) if u!=v])
        changed.append(sa['device']!=sb['device'] or sa['node']!=sb['node'])
        t=np.repeat(np.arange(5),512)[None,:].repeat(8,0).ravel()
        assert y.shape==z.shape==(20480,5) and ids.shape==ix.shape==(8,2560)
        ia,ib=classes(y),classes(z)
        for task in range(5):
            choose=t==task
            f=ia[choose]*4+ib[choose]
            d=np.bincount(f,minlength=16).reshape(4,4)
            assert d.sum()==4096
            v,back=np.unique(ids.ravel()[choose],return_inverse=True)
            cnt=np.bincount(back)
            assert cnt.sum()==4096
            step=np.stack([np.asarray([s for row in trial['trials'] for s in row['length']])[choose] for trial in pair])
            force=np.stack([ia[choose]==1,ib[choose]==1])
            bands=[[int((ff&(ll>lo)&(ll<=hi)).sum()) for lo,hi in [(0,8),(8,32),(32,375)]] for ll,ff in zip(step,force)]
            assert sum(bands[0])==d[1].sum() and sum(bands[1])==d[:,1].sum()
            delta=(ib[choose]==0).astype(float)-(ia[choose]==0).astype(float)
            hit=np.bincount(back,weights=delta)
            cells.append((cnt,hit))
            cross.append(dict(bank=int(k+1),task=TASKS[task],matrix=d.tolist(),force=bands,slots=len(v)))
    def summarize(js):
        c=np.sum([cross[j]['matrix'] for j in js],axis=0)
        s=np.sum([cross[j]['force'] for j in js],axis=0)
        diff=c.sum(0)-c.sum(1)
        n=int(c.sum())
        # Delta-method sandwich for the stratified ratio. Hold bank x task trial share fixed.
        var=0.
        for j in js:
            q,z=cells[j]
            assert len(q)>1
            h=z-z.sum()/q.sum()*q
            var+=float(h@h)*len(q)/(len(q)-1)
        se=100*var**.5/n
        p=100*int(diff[0])/n
        return dict(n=n,old=int(c[0].sum()),new=int(c[:,0].sum()),saved=int(c[1:,0].sum()),
                    lost=int(c[0,1:].sum()),common_failure=int(c[1:,1:].sum()),
                    matrix=c.tolist(),change=diff.tolist(),pp=p,cluster_se_pp=se,
                    ci95_pp=[p-1.96*se,p+1.96*se],force=s.tolist())
    return dict(levels=LABELS,force_at=['1-8','9-32','33-375'],changed_device=changed,
                unequal_initial=start,comparable=not any(start),detail=cross,
                all=summarize(range(25)),tasks={x:summarize(range(i,25,5)) for i,x in enumerate(TASKS)})


def main(trials,screen,alpha,beta):
    cert=json.loads(screen.read_bytes())
    panels=[]
    callers=[]
    for folder,model,scale in (alpha,beta):
        root=trials/folder
        data=panel(root,screen,model,float(scale))
        rows=[parse(root/f'{s}.json',cert,i,model,float(scale)) for i,s in enumerate(SEEDS[1:],1)]
        assert [z[0] for z in rows]==data['rows']
        callers.append(rows)
        panels.append(dict(sha=[v[0]['sha'] for v in rows],actor=model,scale=float(scale),counts=data['counts']))
    records=[[json.loads((trials/a[0]/f'{s}.json').read_bytes()) for a in (alpha,beta)] for s in SEEDS[1:]]
    r=compare(*callers,records)
    z=r['all']
    assert z['n']==COUNT and z['new']-z['old']==z['saved']-z['lost']==z['change'][0]
    for v,j in zip(panels,['old','new'],strict=True):assert v['counts'][1]==z[j]
    r['panels']=panels
    r['screen']=digest(screen)
    r['notes']='Rows are first panel, columns second. One-seed unadjusted normal intervals for resampling slots within bank and task. No training-seed uncertainty.'
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trials',type=Path)
    p.add_argument('screen',type=Path)
    for k in ['alpha','beta']:p.add_argument(k,nargs=3)
    print(json.dumps(main(**vars(p.parse_args())),indent=2,allow_nan=False))
