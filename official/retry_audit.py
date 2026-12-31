"""End-point force in repeats with matched and changed draws, using only sealed archives."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from critical_coverage import restore,network,predict,BASE,MODEL,value,digest
from phase_check import hashed
from case_original import classify
from retry_stats import separate,bins,summarize,joint

SOLVE='bbd4bcaddfe3206726b91b80bc5fb223fb490072cf0726d687fdac4ba5987fc0'
PHASE='c8a51482bcae13e6ff388ffcc23dc4ca04961008c823425367c75bbab0e2cf04'
FIRST='8bba76226a73d61cd3e0c3b9a3394a4c5914c576fb8585da441214f1669d2a19'


def read(file):
    return torch.load(file,map_location='cpu',weights_only=True,mmap=True)['rows']


def current(a):
    y=a['y'].numpy()
    n=a['length'].numpy().astype(np.int64)
    u=classify(y[:,1:],n)
    assert np.array_equal(y[:,2],u==1) and not y[:,0].any()
    return u,n


def band(root,old,arm):
    a=[]
    b=[]
    for j,ver in enumerate(old['version']):
        rows=[]
        for k in '12':
            path=root/'case120band'/f'f{j}{arm}{k}{ver}.pt'
            assert hashed(path)==old['records'][arm+k]['parts'][j]['source']
            rows.append(read(path))
        for x,y in zip(*rows,strict=True):
            assert all(x[k]==y[k] for k in ('bank','draw','block','seed','j','noise'))
            assert all(torch.equal(x[k],y[k]) for k in ('bound','slots','q','limit','friction','scale','raw'))
            u,n=current(x)
            v,m=current(y)
            qa,qb=n.cumsum()-n,m.cumsum()-m
            hit=(u==1)|(v==1)
            equal=np.zeros(len(u),bool)
            for i in np.flatnonzero(hit):
                h=int(min(n[i],m[i]))
                sa=slice(qa[i],qa[i]+h)
                sb=slice(qb[i],qb[i]+h)
                assert torch.equal(x['eps'][sa],y['eps'][sb])
                equal[i]=torch.equal(x['aux'][sa,7:],y['aux'][sb,7:])
            a.append(np.column_stack((u,n,equal)))
            b.append(np.column_stack((v,m,equal)))
    x,y=map(np.concatenate,(a,b))
    assert len(x)==len(y)==102400 and np.array_equal(x[:,2],y[:,2])
    tab=np.bincount(5*x[:,0]+y[:,0],minlength=25).reshape(5,5)
    assert np.array_equal(tab,old['panels'][arm]['table'])
    def order(w,z):
        u,n,s=w.T
        v,m,_=z.T
        def row(keep):
            i=(u==1)&keep
            j=i&(v==1)
            return dict(force=i.sum(),again=j.sum(),same_time=(j&(n==m)).sum(),
                        success=(i&(v==0)).sum(),other=(i&(v>1)).sum(),
                        common_actions=(i&(s>0)).sum(),common_end=((s>0)&j).sum())
        return [row(n>0),row(n==1),row((n>=2)&(n<=8)),row((n>8)&(n<=32)),row(n>32)]
    return dict(forward=order(x,y),reverse=order(y,x),table=tab)


def source(root,p,proof):
    original=read(root/'case120phase'/'formala.pt')
    other=root/'case120ease'/'formala.pt'
    assert proof['proof']['prior']==hashed(other)
    data=read(other)
    assert len(data)==120 and len(original)==40
    end=[]
    first=[]
    ids=[]
    for j,x in enumerate(original):
        v={y['m']:y for y in data[3*j:3*j+3]}
        assert set(v)=={0,2,4}
        u,n=current(x)
        first.append(x['eps'][n.cumsum()-n].numpy())
        ids.append(x['slots'].numpy()+8192*(j//8))
        z=[]
        for k in (0,4):
            y=v[k]
            assert all(x[a]==y[a] for a in ('bank','draw','block','seed','noise'))
            assert all(torch.equal(x[a],y[a]) for a in ('slots','friction','scale'))
            t,m=current(y)
            np.testing.assert_array_equal(first[-1],y['eps'][m.cumsum()-m].numpy())
            z.append(t)
        end.append(np.column_stack(z))
    np.testing.assert_array_equal(p['unit'],np.concatenate(ids))
    # Distinct trials must not reuse the same initial Gaussian vector.
    assert len(np.unique(np.concatenate(first),axis=0))==len(p['unit'])
    y=np.concatenate(end)
    for j,k in enumerate(['0','4']):
        for name,b in [('all',p['unit']>=0),('internal',p['inside']>50)]:
            tab=np.bincount(5*y[b,j]+p['code'][b],minlength=25).reshape(5,5)
            np.testing.assert_array_equal(tab,proof['prior_to_observed'][k][name])
    return y


@torch.no_grad()
def run(root):
    anchors=[('band120formal.json',SOLVE),('phase120formal.json',PHASE),('rapidForce120formal.json',FIRST)]
    assert all(digest(BASE/f)==h for f,h in anchors)
    old,proof,first=[json.loads((BASE/f).read_bytes()) for f,h in anchors]
    assert old['model']==proof['proof']['model']==MODEL
    p,x,audit=restore(root)
    net,risk=network(root,100)
    scores=predict(net,x).softmax(1)[:,1:].double().sum(1).numpy()
    unit=p['unit']
    strata=bins(scores,unit,5*p['bank']+p['task'])
    y=source(root,p,proof)
    c=p['code']
    anypeak=p['peak']>50
    force=c==1
    assert (force<=anypeak).all()
    groups={'terminal':force,'transient':(c==0)&anypeak,'clear':(c==0)&~anypeak,'other':c>1}
    assert (sum(groups.values())==1).all()
    idx=np.select(list(groups.values()),[0,1,2,-1])
    keep,alter=separate(np.column_stack(((y==1).mean(1),(y!=0).mean(1),anypeak,force,c!=0)),unit)
    assert keep.sum()==102400-8383
    same=np.column_stack(((y==1).mean(1),(y!=0).mean(1)))
    t=np.column_stack((same,alter[:,:3]))
    stats=joint(idx,t,keep,unit,strata)
    alt=joint(idx,np.column_stack((same,alter[:,3:],alter[:,2])),keep,unit,strata,seed=1272502)
    how={'all':np.ones(len(idx),bool),'repeat':keep,'once':~keep}
    descriptive={k:{name:summarize(a,b,np.column_stack((same,alter)),unit,p['task'])
                       for name,a in groups.items()} for k,b in how.items()}
    same_scan=first['result']['comparison']['a']
    versions={arm:band(root,old,arm) for arm in ('n','d','s')}
    return value(dict(inputs=dict(anchors),evidence=audit,risk=risk,
                      script=digest(Path(__file__)),stats=digest(BASE/'retry_stats.py'),
                      fixed_command=same_scan,replays=versions,description=descriptive,
                      primary=stats,sensitivity=alt))


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
