"""Outcome timing at native test noise. Positive values mean more failures."""
from pathlib import Path
import json,sys
import numpy as np
from return_times import files,verify,digest,check_slots,read,batch
from hundred_panel import at
from hundred_stats import CODES,WINDOWS,draw_by_task,intervals,SEED
from fresh_incidence import reach,delta

COMP=(('M','P'),('MR','M'))
F=('safety1_32','safety33_375','timeout','failure')
SIGNS=('exposure','hazard','unmatched')
W={92:('early','mid'),100:('late',)}


def kinds(y):
    z=np.stack([(y==1)|(y==2),y==3,y==4,y>0],-1)
    assert np.array_equal(z[...,:3].sum(-1),z[...,3])
    return z.astype(np.int8)


def hist(y,t):
    assert y.shape==t.shape==(5,5,4096)
    assert np.isin(y,range(5)).all() and t.min()>=1 and t.max()<=375
    assert (t[y==4]==375).all() and (t[y==1]<=8).all()
    assert (t[y==2]>8).all() and (t[y==2]<=32).all() and (t[y==3]>32).all()
    c=np.where(y==0,0,1+(y==4))
    keys=(t-1)*3+c
    return np.stack([np.bincount(k.ravel(),minlength=3*375).reshape(375,3)
                     for k in keys.transpose(1,0,2)])


def detail(a,b):
    assert a.shape==b.shape==(5,375,3)
    u,v=[np.stack([reach(l) for l in x]) for x in (a,b)]
    assert np.array_equal(u[:,0],v[:,0])
    z={}
    for key,start,stop in [('early',1,32),('late',33,375),('last25',351,375)]:
        s=slice(start-1,stop)
        d=np.stack([delta(a[j,s,1],b[j,s,1],u[j,s],v[j,s]) for j in range(5)])
        z[key]=dict(per_task=d.tolist(),all=d.sum(0).tolist(),
                    only_one_at_risk=(((u[:,s]>0)^(v[:,s]>0)).sum(1)).tolist())
    z['other']=(a[:,:,2]-b[:,:,2]).sum(1).tolist()
    return z


def run(root,end):
    span=W[end]
    refs={}
    slots=None
    rows=[]
    names=[]
    tables={}
    amounts={}
    pieces={}
    for w in span:
        ys={m:[] for m in CODES}
        for a in WINDOWS[w]:
            f=Path(f'hundredPoint{a}.json')
            raw=json.loads(f.read_bytes())
            verify(raw)
            refs[f.name]=digest(f)
            assert raw['at']==a*1000 and raw['order']==['s84plain84']+[at(a,m)[0] for m in CODES]
            for m,key in zip(CODES,raw['order'][1:],strict=True):
                y,u=files(root,raw,key)
                check_slots(u)
                if slots is None:
                    slots=u
                np.testing.assert_array_equal(u,slots)
                assert (y==0).sum()==raw['totals'][key]['success']
                t=[]
                for r in raw['records']:
                    d=read(root/'fiveBanks'/str(r['seed'])/(key+'.json'),r['models'][key]['record'])
                    t.append(batch([j['length'] for j in d['trials']]))
                h=hist(y,np.stack(t))
                assert (h.sum((1,2))==20480).all()
                tag=m+'_'+w
                tables[tag]=tables.get(tag,0)+h
                ys[m].append(kinds(y))
        for m in CODES:
            ys[m]=np.stack(ys[m],-2)
            amounts[m+'_'+w]=ys[m].sum((0,2,3)).tolist()
        for l,r in COMP:
            short=w+'_'+l+'_'+r
            diff=ys[l]-ys[r]
            parts=pieces[short]=detail(tables[l+'_'+w],tables[r+'_'+w])
            by_task=diff.sum((0,2,3))
            for i,c in enumerate(('early','late')):
                np.testing.assert_allclose(by_task[:,i],np.sum(parts[c]['per_task'],1),atol=1.e-9)
            np.testing.assert_array_equal(by_task[:,2],parts['other'])
            rows.append(diff.reshape(*slots.shape,-1))
            names.extend([short+'_'+s for s in F])
    # Window averages of four paired checkpoints. Keep the original cluster together.
    mat=np.concatenate(rows,-1)
    def avg(v):
        return v.reshape(*v.shape[:-1],-1,4,4).mean(-2).reshape(*v.shape[:-1],-1)
    point=avg(mat.mean((0,1,2))*100.)
    boot=avg(draw_by_task(mat,slots,5000).mean(0))
    assert len(names)==len(point)==8*len(span)
    out=intervals(dict(zip(names,point)),dict(zip(names,boot.T)),names)
    return dict(end=end,summary=out,seed=SEED,reps=5000,raw_files=60*len(span),inputs=refs,
                columns=F,per_task_counts=amounts,terms=SIGNS,details=pieces,
                histograms={k:v.tolist() for k,v in tables.items()})


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False,separators=(',',':')))
