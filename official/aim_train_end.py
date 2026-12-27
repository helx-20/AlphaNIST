"""Reconcile both training endpoints, fixed-window advice magnitudes and path costs."""
from pathlib import Path
import json,sys
import numpy as np
from action_train_end import (digest,W,MARGIN,LEFT,FIELDS,TASKS,RESULT,endpoints,flags,check_sum,sums)

ARMS=('aimzero','aimstep','rayzero','raystep')
LINEAR=ARMS
FIELDS_U=('n','positive','negative','limited','u2','h','h2','ah','a2','sign_change',
          'd2','parallel2','orthogonal2','residual2','desired2','u_d','above','defined',
          'axis_residual2','above_step','step_limited','work','before_cap2','d_parallel','length')
INITIAL='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'
BUNDLE='773e62f7a01fad1bb2b0a0d0fc415f52b309b242273d7537271be63c5f440601'
PREVIOUS='f1dddd3e0295b69344df69dfa521d3596a073dc792db4247e82944db03e05bb4'
assert digest(Path(__file__).with_name('action_train_end.py'))==PREVIOUS


def inspect_rows(tag,x):
    """Check identities on every iteration and on reduced sums."""
    assert tag in ARMS and x.ndim==2 and x.shape[1]==len(FIELDS_U)
    assert np.isfinite(x).all()
    h=dict(zip(FIELDS_U,x.T,strict=True))
    n=h['n']
    assert (n>0).all() and (n<=4000*32*W).all() and ((n%(32*W))==0).all()
    for k in ('positive','negative','limited','sign_change','defined','above','above_step','step_limited'):
        assert (h[k]>=0).all() and (h[k]<=n).all() and (h[k]==np.rint(h[k])).all()
    assert (h['positive']+h['negative']<=n).all()
    assert (h['above_step']<=h['above']).all() and (h['above']<=h['defined']).all()
    assert (h['u2']<=n/16+1e-7).all() and (h['desired2']<=n/16+1e-7).all()
    for k,j in (('u2','limited'),('desired2','step_limited')):
        assert (h[k]>=h[j]/16-1e-7).all()
    for k in ('h2','a2','d2','desired2','parallel2','orthogonal2','residual2','axis_residual2',
              'before_cap2','work','length'):
        assert (h[k]>=0).all()
    def eq(a,b):
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-7)
    def le(a,b):
        assert (a<=b*(1+1e-10)+1e-7).all()
    le(h['u2'],h['before_cap2'])
    le(h['work'],h['residual2'])
    le(h['length']**2,n*h['desired2'])
    le(h['d_parallel']**2,n*h['parallel2'])
    le(h['ah']**2,h['h2']*h['a2'])
    le(h['u_d']**2,h['parallel2']*h['desired2'])
    le(h['h']**2,n*h['h2'])
    g=int(tag.endswith('step'))
    if g:
        np.testing.assert_array_equal(h['above'],h['above_step'])
    eq(h['d2'],h['parallel2']+h['orthogonal2'])
    eq(h['axis_residual2'],h['parallel2']+g*(h['desired2']-2*h['u_d']))
    eq(h['residual2'],h['axis_residual2']+(0 if tag.startswith('ray') else h['orthogonal2']))


def sessions(u,tag,r,n):
    assert u['bundle']==r['bundle']==BUNDLE and u['tag']==tag
    assert u['active']==r['active']==(tag in LINEAR)
    assert tuple(r['sums'])==u['fields']==FIELDS_U
    x=u['rows'].numpy()
    assert x.shape==(n,len(FIELDS_U)) and np.isfinite(x).all() and n in (36,4000)
    np.testing.assert_allclose(x.sum(0),list(r['sums'].values()),atol=.000001,rtol=1.e-10)
    assert u['base']==r['origin']==INITIAL
    assert u['sd'].tolist()==r['sd'] and len(r['sd'])==8
    assert all(a>0 and np.isfinite(a) for a in r['sd'])
    inspect_rows(tag,x)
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
    assert s['tag']==tag and s['shared']==False and s['bonus']==False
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


def verify(r,tag,first,n):
    assert first in (74,76) and n in (36,4000) and tag in ARMS
    k=72 if first==74 else 76
    assert r['stem']==f'Renew{tag.capitalize()}S{first}U{n}' and r['age']==1000*k+n
    assert r['method']=='growtree' and r['arm']=='tree' and r['limit']==40
    assert r['updates']==r['entropy_on']==n and r['entropy_off']==r['solver_faults']==0
    assert r['parent']==r['start'] and r['ranking']=='1+1e6*sum(b^2)'
    assert r['ticks']==n*32 and r['total']['steps']==2*n*32*W
    assert r['model']['optimizer_steps']==(r['age']+1)*20
    assert r['total']['failed']==sum(x['raw_failures'] for x in r['ranks'])
    assert r['total']['safety']==sum(x['safety'] for x in r['ranks'])
    assert [v['at'] for v in r['changes']]==[512 if n==36 else 64000,n*32]
    assert [u['seed'] for u in r['ranks']]==[u['seed'] for u in r['pairing']]==[first,first+1]
    for p in r['pairing']:
        c=p['contrast']
        assert c['tag']==tag and c['shared']==False and c['bonus']==False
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
        name=f'Renew{tag.capitalize()}S{first}U{n}'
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
