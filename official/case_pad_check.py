"""Check the authored USD geometry before actions. No trace data enter the sampler."""
from pathlib import Path
import numpy as np
import torch,sys,json
from case_pads import SEAL,geometry,screen,pose,accuracy,digest
from case_train_check import read,describe
from case_original import collect,SEEDS
HERE=Path(__file__).resolve().parent
TOL=(0.,.1,.5,1.)


def features(depth,tol):
    hf,fx=(depth[:,i]>tol for i in range(2))
    left,right=hf.any(1),fx.any(1)
    both=(hf&fx).any(1)
    return dict(total=np.ones(len(hf),bool),neither=~left&~right,held_only=left&~right,
                fixed_only=right&~left,separate=left&right&~both,same=both)


def summary(c,depth,key):
    def stat(u):
        return [int(u.sum()),*[int(v[u].sum()) for v in key.values()]]
    result={}
    for tol in TOL:
        terms=features(depth,tol)
        assert (sum(v.astype(int) for k,v in terms.items() if k!='total')==1).all()
        result[str(tol)]={k:[stat(u),*[stat(u&(c%5==i)) for i in range(5)],
           stat(u&(c==5)),stat(u&(c==9)),stat(u&((c//5)==6))] for k,u in terms.items()}
    return dict(columns=['slots']+list(key),order=['all','gear','pin16','pin12','rod','plug',
            'gear_assembled','plug_assembled','near_grasped'],levels=result)


def show(s,c,i,ge,depth):
    y=pose(s[i],c[i]%5,ge)
    raw=np.stack([y['held'],y['fixed']])
    np.testing.assert_allclose(np.maximum(raw,0),depth[i],atol=1.e-7,rtol=1.e-7)
    return dict(**y,task=int(c[i]%5),tag=int(c[i]//5),same_depth=float(raw.min(0).max()))


def training(root,ge):
    d,cert,b=read(root,'formal','b')
    f=HERE/'caseMech119formal.json'
    assert describe(d,cert,'formal')==json.loads(f.read_bytes())
    s,c=b['state'].numpy(),b['cells'].numpy()
    err=accuracy(s,c,d,ge[0])
    assert err.shape==(4,262144) and err.max()<.02
    grip_width=np.stack([q['start'][:,9] for q in d])
    np.testing.assert_allclose(grip_width.mean(0),s[:,20:22].mean(1),atol=1e-5,rtol=0)
    alarm=np.stack([q['y'] for q in d],1)
    depth=screen(s,c,ge)
    force=alarm[:,:,2].sum(1)
    speed=alarm[:,:,1].sum(1)
    keys=dict(any=force>0,all4=force==4,alerts=force,velocity=speed>0)
    rows={}
    for mark,val in [('T',force),('V',speed)]:
        for j,i in enumerate(np.flatnonzero(val)):
            rows[mark+'%02d'%(j+1)]=show(s,c,i,ge,depth)
    return dict(raw=digest(f),rows=rows,report=summary(c,depth,keys),grip_max_mm=err.max(1).tolist())


def evaluation(root,ge):
    z,proof=collect(root)
    raw=[]
    for seed in SEEDS:
        b=torch.load(root/'fiveBanks'/str(seed)/'bank.pt',map_location='cpu',weights_only=True)
        raw.append((b['state'].numpy(),b['cells'].numpy()))
    s,c=(np.concatenate(v) for v in zip(*raw))
    g=z['slotid'].ravel()
    used=np.unique(g)
    a=z['a'].reshape(-1,14)
    n=z['n'].reshape(-1,14)
    depth=screen(s,c,ge)
    y=(a[:,6]==1)&(n[:,6]==1)
    fail=a[:,6]>0
    total=np.bincount(g,minlength=len(c))
    count=lambda bit:np.bincount(g[bit],minlength=len(c))
    seen=count((a==0).any(1))
    ids=np.unique(g[seen[g]==0])
    assert len(ids)==13 and len(used)==37530 and y.sum()==35
    ref=json.loads((HERE/'caseHistory119.json').read_bytes())
    assert ref['prior']==proof
    rare={k:j+1 for j,k in enumerate(ids)}
    bad=(a[:,6]>0).cumsum()
    rows=[]
    for i in np.unique(g[y]):
        feat=show(s,c,i,ge,depth)
        tag=rare.get(i)
        if tag:
            r=ref['rows'][tag-1]
            assert r['bank']==i//8192+1 and r['task']==feat['task'] and r['attempts']==total[i] and r['tag']==feat['tag']
        rows.append(dict(**feat,case_id=tag,attempts=int(total[i]),first=int(np.sum(y&(g==i))),
                         won=int(((a[:,6]==0)&(g==i)).sum()),examples=bad[y&(g==i)].tolist()))
    rows.sort(key=lambda v:v['examples'][0])
    assert sum(len(v['examples']) for v in rows)==35
    p=dict(attempts=total,first=count(y),first_slots=count(y)>0,fail=count(fail),ever_won=count(~fail)>0,
           never_won=seen==0)
    return dict(raw=digest(HERE/'caseHistory119.json'),rows=rows,
                report=summary(c[used],depth[used],{k:v[used] for k,v in p.items()}))


if __name__=='__main__':
    torch.set_num_threads(2)
    rt,lab=map(Path,sys.argv[1:])
    geo=geometry(lab)
    print(json.dumps(dict(files=SEAL,training=training(rt,geo),evaluation=evaluation(rt,geo)),
                     allow_nan=False,sort_keys=True))
