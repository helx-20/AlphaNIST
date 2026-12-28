"""Authenticate pool receipts and compact actor-gradient cross products on the collection machine."""
from pathlib import Path
import json,re,sys
import torch
import numpy as np

from dense_gram import digest,locate_std,TABLES,START,NETS
from balance_meter import N,DIM,STEPS
from subset_rows import inspect
from subset_config import METHODS,schedule,TUNING,serial
from shuffle_replay import perm_seed
from energy_select import scatter,control


def stamp(s):
    return isinstance(s,str) and re.fullmatch('[0-9a-f]{64}',s) is not None


def check_update(parent,run,i,rank):
    x=parent['replay']
    assert set(x['groups'])==set(METHODS)
    assert stamp(x['parameter']) and 1.e-6<x['lr']<.011
    groups=x['groups']
    assert all(len(t)==4 for t in groups.values())
    orders={}
    norms=[]
    errors=[]
    for m in METHODS:
        items=groups[m]
        ids=[v['order'] for v in parent['groups'][m]['entries']]
        assert [u['ids'] for u in items]==ids
        rates=[]
        for j,e in enumerate(items):
            assert stamp(e['ids']) and len(e['updates'])==2 and all(map(stamp,e['updates']))
            assert len(set(e['updates']))==2
            assert 0<e['mass']<N*32*2.8 and 0<=e['failure']<=N*32
            line=parent['groups'][m]['entries'][j]
            assert (e['mass'],e['failure'])==(line['mass'],line['failure'])
            rec=e['records']
            assert len(rec)==2+(run=='pilot')
            assert len({z['normalization'] for z in rec})==1
            for k,z in enumerate(rec):
                assert z['seed']==perm_seed(serial(i,j),rank,k%2)
                assert z['step']==1680020 and len(z['rates'])==20 and all(1.e-6<u<.011 for u in z['rates'])
                assert all(stamp(z[p]) for p in ('order','normalization','actor','critic'))
                assert z['order']==orders.setdefault((j,k%2),z['order'])
            rates.extend(v['rates'] for v in rec[:2])
            if run=='pilot':
                r=e['repeat']
                assert r['rates'] and r['identical']==(rec[0]==rec[2])
                assert 0<=r['relative']<1e-4 and 0<=r['peak']<1.
                assert rec[0]['rates']==rec[2]['rates']
                errors.append(r['relative'])
            else:
                assert e['repeat'] is None
        norms.append(np.mean(rates,axis=0).tolist())
    assert len(set(orders.values()))==8
    return dict(rate=norms,worst=max(errors,default=None))


def mutual(rows):
    a,b=rows
    assert a['lr']==b['lr'] and a['parameter']==b['parameter']
    assert a['moments']==b['moments']
    for m in METHODS:
        for u,v in zip(a['groups'][m],b['groups'][m],strict=True):
            assert u['updates']==v['updates']
            for x,y in zip(u['records'],v['records'],strict=True):
                assert x['order']!=y['order'] and x['rates']==y['rates']


def admission(x,n=N):
    from target_training import fingerprint
    audit=x['audit']
    w=np.asarray(audit['weight'])
    e=np.asarray(audit['energy'])
    a=np.asarray(audit['aux'])
    f=np.asarray(audit['failures'])
    fw=np.asarray(audit['failed_weight'])
    assert a.shape==(4*n,8) and f.shape==w.shape==e.shape==fw.shape==(4*n,)
    assert np.array_equal(a[:,0],w) and f.dtype.kind in 'iu' and np.all((f>=0)&(f<=32))
    assert np.all(e>=0) and np.all(fw>=0) and np.array_equal(fw>0,f>0) and np.all(fw<=w)
    assert f.sum()==x['failed'] and set(audit['orders'])==set(METHODS)
    v=control(a,32)
    c,b,k=[np.asarray(audit['orders'][m]) for m in METHODS]
    assert c.shape==b.shape==k.shape==(4,n)
    assert np.array_equal(c.ravel(),np.arange(4*n)) and np.array_equal(np.sort(b.ravel()),c.ravel())
    assert k.dtype.kind in 'iu' and k.min()>=0 and k.max()<4*n
    for name,order in zip(METHODS,(c,b,k),strict=True):
        for j,ids in enumerate(order):
            line=x['groups'][name]['entries'][j]
            assert len(np.unique(ids))==n and line['order']==fingerprint([torch.from_numpy(ids)])
            assert f[ids].sum()==line['failure']
            np.testing.assert_allclose(w[ids].sum(),line['mass'],rtol=1.e-10)
    spec=x['selection']
    assert len(spec['groups'])==4 and spec['settings']==TUNING
    trace=np.asarray(spec['trace'])
    assert trace.shape==(TUNING['loops']+1,5) and np.isfinite(trace).all()
    np.testing.assert_allclose(trace[:,:4].sum(1),trace[:,4],rtol=1e-9,atol=1.e-9)
    assert np.all(np.diff(trace[:,-1])<=1.e-6*abs(trace[0,-1])+1.e-7)
    for i,r in enumerate(spec['groups']):
        assert 0<=r['swaps']<=TUNING['loops']*n and int(np.setdiff1d(k[i],b[i]).size)==r['replaced']
        assert np.array_equal(np.sort(f[b[i]]),np.sort(f[k[i]]))
        before=[float(u[b[i]].sum()) for u in (fw,fw**2)]
        after=[float(u[k[i]].sum()) for u in (fw,fw**2)]
        np.testing.assert_allclose(before,r['before'],rtol=1.e-10)
        np.testing.assert_allclose(after,r['after'],rtol=1.e-10)
        for old,new in zip(before,after,strict=True):
            assert abs(new-old)<=.01000001*old
        np.testing.assert_allclose(r['original_energy'],e[b[i]].sum())
        np.testing.assert_allclose(r['final_energy'],e[k[i]].sum())
        cap=np.maximum(1.,abs(v[b[i]].sum(0)))
        actual=v[k[i]].sum(0)
        assert np.all(abs(actual)<=cap+1.e-7)
        np.testing.assert_allclose(cap,r['allowed'],atol=1e-7)
        np.testing.assert_allclose(actual,r['observed'],atol=1e-7)
    visits=np.bincount(k.ravel(),minlength=len(w))
    assert visits.max()<=4 and spec['multiplicity']==np.bincount(visits,minlength=5).tolist()
    assert len(x['coverage'])==5
    for times,q in enumerate(x['coverage']):
        take=visits==times
        assert q['count']==take.sum() and len(q['failed'])==len(q['mass'])==5
        assert sum(q['failed'])==f[take].sum()
        np.testing.assert_allclose(sum(q['mass']),fw[take].sum(),atol=1e-8)
        np.testing.assert_allclose(q['energy'],e[take].sum(),atol=1e-8)


def summarize(folder,run,i):
    paths=[folder/f'report-{i}-{r}.json' for r in range(2)]
    reports=[json.loads(p.read_bytes()) for p in paths]
    rows=[v['measure'] for v in reports]
    file=folder/f'vector-{i}.pt'
    assert digest(file)==rows[0]['file'] and 'file' not in rows[1]
    vectors=torch.load(file,map_location='cpu',weights_only=True)
    assert set(vectors)=={'gradient','update'}
    z=vectors['gradient']
    delta=vectors['update']
    assert delta.shape==(3,DIM) and delta.dtype==torch.float64 and torch.isfinite(delta).all()
    assert z.shape==(3,2,DIM) and z.dtype==torch.float32 and torch.isfinite(z).all()
    compact=[]
    within=[]
    for rank,r in enumerate(reports):
        assert r['part']==run and r['actor']==START and r['network']==NETS
        x=rows[rank]
        assert (x['table'],x['index'],x['rank'],x['seed'])==(TABLES[0],i,rank,97000000+20*i+rank)
        assert x['nsteps']==STEPS==480 and x['rows']==4*N*32
        c=x['count']
        assert c[0]==0 and min(c)==0 and c[1]==sum(c[2:])==x['starts']-N
        assert N<=x['starts']<=N*(STEPS+1) and 0<x['slots']<=x['starts'] and x['sd']>0 and x['mass']>0
        assert 0<=x['failed']<=c[3]+c[4]
        assert x['projection']['columns']>x['projection']['dim']>0 and max(x['projection']['gap'])<.001
        assert set(x['groups'])==set(METHODS)
        admission(x)
        assert x['wide']['dim']==30736 and max(x['wide']['gap'])<.001
        receipts=check_update(x,run,i,rank)
        for j in range(4):
            assert len({x['groups'][m]['entries'][j]['rng'] for m in METHODS})==1
        for j,m in enumerate(METHODS):
            y=x['groups'][m]
            assert len(y['entries'])==4 and min(y['within'])>0
            assert all(rows[0]['groups'][m][k]==y[k] for k in ('within','mean_sq'))
            np.testing.assert_allclose(z[j].double().square().sum(1).numpy(),y['mean_sq'],rtol=2e-6,atol=1e-14)
            ms=np.array([[a['true_norm'],a['norm'][1]] for a in y['entries']])
            np.testing.assert_allclose(np.square(ms).mean(0),np.add(y['mean_sq'],y['within']),rtol=1e-9,atol=1e-12)
            assert sum(v['failure'] for v in y['entries'])==x['failed']
            if m!='subset':
                assert abs(sum(v['mass'] for v in y['entries'])/(x['mass']*x['rows'])-1)<1e-10
            for a in y['entries']:
                inspect(a)
                assert a['std']>0 and 0<a['mass']<N*32*2.8 and 0<=a['gap']<.05
                assert 0<=a['relative_sweep']<.01
                assert 0<a['shuffle']==scatter(a['row_square'],a['mean_square'],N*32)
                if run=='pilot':
                    assert a['relative']<.01 and a['cosine']>.999
                else:
                    assert 'relative' not in a
            if not rank:
                within.append(y['within'])
        c={key:value for key,value in x.items() if key not in ('groups','audit','replay')}
        c['entries']={m:x['groups'][m]['entries'] for m in METHODS}
        c.update(receipts)
        compact.append(c)
    for j in range(4):
        for m in METHODS:
            a,b=[r['groups'][m]['entries'][j] for r in rows]
            assert a['true_norm']==b['true_norm'] and a['norm']==b['norm'] and a['rng']!=b['rng']
    mutual([y['replay'] for y in rows])
    u=rows[0]['replay']
    w=u['moments']
    p,h,e=[np.array(w[k]) for k in ('order','dispersion','second')]
    assert p.shape==h.shape==e.shape==(3,) and p.min()>0 and h.min()>0
    np.testing.assert_allclose(p/2+h+delta.square().sum(-1).numpy(),e,rtol=1e-10,atol=1e-17)
    for card,raw in zip(compact,rows,strict=True):
        for m in METHODS:
            entries=card['entries'][m]
            four=np.asarray([v['account'] for v in entries]).sum(0)
            k=np.ones(5) if m!='subset' else np.arange(5)
            for col,field in [(1,'failed'),(2,'mass')]:
                expected=k@np.asarray([s[field] for s in card['coverage']])
                np.testing.assert_allclose(four[1,:,col],expected,rtol=1.e-8)
    shuffle=[sum(np.mean([a['shuffle'] for a in x['groups'][m]['entries']]) for x in rows)/4 for m in METHODS]
    details=[{k:t for k,t in rows[0]['groups'][m].items() if k!='entries'} for m in METHODS]
    assert rows[0]['initial']!=rows[1]['initial'] and rows[0]['first_rng']!=rows[1]['first_rng']
    return dict(index=i,hashes=[digest(p) for p in paths],cards=compact,detail=details,
                within=np.array(within).T.tolist(),shuffle=shuffle,**w,parameter=u['parameter'],lr=u['lr'],
                vector=digest(file)),z.transpose(0,1),delta


def cross(x):
    total=x.sum(0,dtype=torch.double)
    for v in x:
        v=v.double()
        diag=v@v.transpose(-2,-1)
        other=v@total.transpose(-2,-1)-diag
        yield dict(self=diag.tolist(),other=other.tolist())


def read(work,folder,model,part,g):
    tag=folder.name
    assert re.fullmatch('Subset97'+part.title()+'[a-z]',tag) and g in (0,2,4,6)
    assert (work/(tag+'.out')).read_text().splitlines()[-1]=='DONE'
    log=work/(tag+'.log')
    lines=log.read_text().splitlines()
    ids=schedule(part)
    assert [x for x in lines if x.startswith('HOST_RUN ')]==[
        f'HOST_RUN {tag} {g} {g+1} 2b21af59b17d7dd645db68b61eb457d396cfbf9f ca85061c5b88f49a4369e77dfc3857e8aa1e7bdf']
    for text in ('SUBSET_BEGIN','SUBSET_END'):
        assert sorted(x for x in lines if x.startswith(text+' '))==[
             f'{text} {r} {part} {START} {NETS}' for r in (0,1)]
    assert sorted((int(x.split()[1]),int(x.split()[2])) for x in lines if x.startswith('SUBSET_SAMPLE '))==[
        (r,i) for r in range(2) for i in ids]
    assert len(list(folder.glob('report-*.json')))==2*len(ids)
    assert len(list(folder.glob('vector-*.pt')))==len(ids)
    offset=locate_std(model)
    x=torch.empty((len(ids),2,3,DIM),dtype=torch.float32)
    changes=torch.empty((len(ids),3,DIM),dtype=torch.float64)
    rows=[]
    for j,i in enumerate(ids):
        row,y,delta=summarize(folder,part,i)
        changes[j].copy_(delta)
        rows.append(row)
        x[j].copy_(y)
    for a,r in zip(rows,cross(x),strict=True):
        a.update(r)
    for a,r in zip(rows,cross(changes),strict=True):
        a['updates']=r
    assert len({q['parameter'] for q in rows})==len({q['lr'] for q in rows})==1
    for key in ('initial','first_rng','resets'):
        assert len({b[key] for v in rows for b in v['cards']})==2*len(ids)
    return dict(part=part,methods=METHODS,actor=START,network=NETS,raw_log=digest(log),gpu=[g,g+1],tag=tag,
                size=DIM,offset=offset,rows=rows)


if __name__=='__main__':
    torch.set_num_threads(3)
    work,folder,model,part,g,out=sys.argv[1:]
    data=read(Path(work),Path(folder),Path(model),part,int(g))
    with open(out,'x') as file:
        json.dump(data,file,sort_keys=True,separators=(',',':'),allow_nan=False)
        file.write('\n')
    print(part,len(data['rows']),digest(Path(out)))
