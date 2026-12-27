"""Reconcile both training endpoints, fixed-window advice magnitudes and path costs."""
from pathlib import Path
import json,sys
import numpy as np
from action_train_end import (digest,W,MARGIN,LEFT,FIELDS,TASKS,RESULT,endpoints,flags,check_sum,sums)

ARMS=('baseredo','focuspair','meanredo','riskmean')
LINEAR=ARMS[2:]
FIELDS_U=('n','positive','negative','limited','u2','h','h2','ah','a2','sign_change')
BUNDLE='773e62f7a01fad1bb2b0a0d0fc415f52b309b242273d7537271be63c5f440601'
PREVIOUS='f1dddd3e0295b69344df69dfa521d3596a073dc792db4247e82944db03e05bb4'
assert digest(Path(__file__).with_name('action_train_end.py'))==PREVIOUS


def sessions(u,tag,r,n):
    assert u['bundle']==r['bundle']==BUNDLE and u['tag']==tag
    assert u['active']==r['active']==(tag in LINEAR)
    assert tuple(r['sums'])==u['fields']==FIELDS_U
    x=u['rows'].numpy()
    assert x.shape==(n,len(FIELDS_U)) and np.isfinite(x).all() and n in (36,4000)
    np.testing.assert_allclose(x.sum(0),list(r['sums'].values()),atol=.000001,rtol=1.e-10)
    if tag not in LINEAR:
        assert not x.any()
        return []
    assert (x[:,0]==32*W).all() and (x[:,1]+x[:,2]<=x[:,0]).all()
    assert (x[:,4]<=.25**2*x[:,0]+1.e-8).all()
    assert (x[:,7]**2<=x[:,6]*x[:,8]+1.e-8).all()
    edges=[0,16,36] if n==36 else list(range(0,n+1,100))
    return [dict(first=i+1,last=j,sums=dict(zip(FIELDS_U,x[i:j].sum(0).tolist(),strict=True)))
            for i,j in zip(edges[:-1],edges[1:],strict=True)]


def rank(folder,tag,n,r,p):
    import torch
    seed=r['seed']
    assert seed==p['seed'] and r['steps']==W*n*32 and p['ticks']==n*32
    def take(file,h):
        path=folder/f'{file}-{seed}.pt'
        assert digest(path)==h
        return torch.load(path,map_location='cpu',weights_only=True)
    tree=take('tree',r['record'])
    assert tree['seed']==seed and tree['ticks']==n*32
    at,slots=tree['draw_summary']['resets'].numpy().astype(np.int64).T
    assert len(at)==r['total_draws']
    tasks=tree['slots']['cells'].numpy()%5
    assert tasks.shape==(262144,)
    del tree
    rows=take('coverage-tree',r['coverage'])
    assert rows['fields'][:5]==['index','root','slot','safety','weight']
    fail=rows['rows'].numpy()
    assert len(fail)==r['raw_failures'] and fail[:,3].sum()==r['safety']
    tape=take('pool',r['tape'])
    assert tape['seed']==seed
    moves=tape['moves'].numpy()
    del tape
    assert len(moves)==r['branches']['copies']==p['count']
    t,a,b,x,y,task=endpoints(at,moves,fail,n*32,slots,tasks)
    del moves,at,slots
    ticks=n*32
    z=flags(t,a,b,x,y,ticks)
    assert p['paired']==int(z['paired_steps'].sum()) and p['crossed']==int(z['cross_block'].sum())
    aa=(x>=0)&(a<=b)
    bb=(y>=0)&(b<=a)
    for k,mask in [('exits',aa|bb),('src_end',aa),('dst_end',bb),('both',aa&bb),('active',~(aa|bb))]:
        assert p[k]==int(mask.sum())
    s=p['contrast']
    assert s['tag']==tag and s['shared']==False and s['bonus']==(tag=='focuspair')
    assert s['beta']==4 and 0<=p['error']<2.e-5
    groups={}
    for left in LEFT:
        g=s['groups'][str(left)]
        assert set(g)==set(FIELDS)
        check=sums(z,(32-t%32)==left)
        assert all(g[k]==check[k] for k in FIELDS[:7])
        h={**g,**check}
        check_sum(h,s['bonus'])
        groups[str(left)]=h
    full=z['full']
    # Each cell counts one pair. The last 350 steps are excluded by split time, never by outcome.
    q=(task[full].astype(np.int64)*3+x[full])*3+y[full]
    table=np.bincount(q,minlength=45).reshape(5,3,3)
    assert np.bincount(task.astype(np.int64),minlength=5).tolist()==r['branches']['by_task']
    by_task=[]
    for i,row in enumerate(table):
        w=sums(z,task==i)
        assert row.sum()==w['full'] and row[0,1:].sum()+row[1:,0].sum()==w['full_flips']
        by_task.append(w)
    for k in z:
        assert sum(w[k] for w in by_task)==sum(g[k] for g in groups.values())
    extra=sessions(take('action',p['record'])['advice'],tag,p['advice'],n)
    return dict(seed=seed,groups=groups,by_task=by_task,table=table.tolist(),windows=extra,
                noise_steps=int(z['tail_steps'].sum()) if s['shared'] else 0)


def job_stem(tag,first,n):
    assert tag in ARMS and first in (74,76) and n in (36,4000)
    disk='riskretry' if (tag,first)==('riskmean',76) else tag
    return f'Renew{disk.capitalize()}S{first}U{n}'


def verify(r,tag,first,n):
    assert first in (74,76) and n in (36,4000) and tag in ARMS
    k=72 if first==74 else 76
    assert r['stem']==job_stem(tag,first,n) and r['age']==1000*k+n
    assert r['method']=='growtree' and r['arm']=='tree' and r['limit']==40
    assert r['updates']==r['entropy_on']==n and r['entropy_off']==r['solver_faults']==0
    assert r['parent']==r['start'] and r['ranking']==('1+p*(1-p)' if tag=='riskmean' else '1+1e6*sum(b^2)')
    assert r['ticks']==n*32 and r['total']['steps']==2*n*32*W
    assert r['model']['optimizer_steps']==(r['age']+1)*20
    assert r['total']['failed']==sum(x['raw_failures'] for x in r['ranks'])
    assert r['total']['safety']==sum(x['safety'] for x in r['ranks'])
    assert [v['at'] for v in r['changes']]==[512 if n==36 else 64000,n*32]
    assert [u['seed'] for u in r['ranks']]==[u['seed'] for u in r['pairing']]==[first,first+1]
    for p in r['pairing']:
        c=p['contrast']
        assert c['tag']==tag and c['shared']==False and c['bonus']==(tag=='focuspair')
        assert sum(g['pairs'] for g in c['groups'].values())==p['count']
        assert set(c['groups'])==set(map(str,LEFT))
        assert c['examples']==([0,1,15,35] if n==36 else [0,1,15,1999,2000,3999])
        assert p['exits']+p['active']==p['count']
        assert p['src_end']+p['dst_end']-p['both']==p['exits']
    return k


def run(root,first,n):
    import torch
    torch.set_num_threads(2)
    bundle={}
    for tag in ARMS:
        name=job_stem(tag,first,n)
        f=Path(name+'.json')
        r=json.loads(f.read_bytes())
        verify(r,tag,first,n)
        assert digest(f.with_suffix('.log'))==r['log'] and f.with_suffix('.out').read_text().splitlines()[-1]=='DONE'
        if first==76:
            prev=Path(f'Renew{tag.capitalize()}S74U4000.json')
            a=json.loads(prev.read_bytes())
            verify(a,tag,74,4000)
            assert r['parent']==a['model']['sha'] and r['initial_lr']==a['lr']
        folder=root/'target20'/'search'/name
        rows=[rank(folder,tag,n,v,p) for v,p in zip(r['ranks'],r['pairing'],strict=True)]
        bundle[tag]=dict(stem=name,proof=digest(f),parent=r['parent'],model=r['model']['sha'],ranks=rows)
    assert len({v['model'] for v in bundle.values()})==4
    assert len({v['parent'] for v in bundle.values()})==(1 if first==74 else 4)
    return dict(code=digest(Path(__file__)),previous=PREVIOUS,first=first,updates=n,margin=MARGIN,
                tasks=TASKS,labels=RESULT,groups=bundle)


if __name__=='__main__':
    assert len(sys.argv)==4
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])),indent=1,allow_nan=False))
