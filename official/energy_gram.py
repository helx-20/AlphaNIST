"""Authenticate pool receipts and compact actor-gradient cross products on the collection machine."""
from pathlib import Path
import json,re,sys
import torch
import numpy as np

from dense_gram import digest,locate_std,TABLES,START,NETS
from energy_meter import N,DIM,METHODS,schedule,STEPS
from energy_select import scatter,control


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
    assert len(spec['groups'])==4
    for i,r in enumerate(spec['groups']):
        assert 0<=r['swaps']<=4*n and int(np.setdiff1d(k[i],b[i]).size)==r['replaced']
        assert np.array_equal(np.sort(f[b[i]]),np.sort(f[k[i]]))
        assert 0<=r['final']<=r['original']*(1+1.e-10)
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
    z=torch.load(file,map_location='cpu',weights_only=True)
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
            if m!='energy':
                assert abs(sum(v['mass'] for v in y['entries'])/(x['mass']*x['rows'])-1)<1e-10
            for a in y['entries']:
                assert a['std']>0 and 0<a['mass']<N*32*2.8 and 0<=a['gap']<.05
                assert 0<=a['relative_sweep']<.01
                assert 0<a['shuffle']==scatter(a['row_square'],a['mean_square'],N*32)
                if run=='pilot':
                    assert a['relative']<.01 and a['cosine']>.999
                else:
                    assert 'relative' not in a
            if not rank:
                within.append(y['within'])
        c={key:value for key,value in x.items() if key not in ('groups','audit')}
        c['entries']={m:x['groups'][m]['entries'] for m in METHODS}
        compact.append(c)
    for j in range(4):
        for m in METHODS:
            a,b=[r['groups'][m]['entries'][j] for r in rows]
            assert a['true_norm']==b['true_norm'] and a['norm']==b['norm'] and a['rng']!=b['rng']
    shuffle=[sum(np.mean([a['shuffle'] for a in x['groups'][m]['entries']]) for x in rows)/4 for m in METHODS]
    details=[{k:t for k,t in rows[0]['groups'][m].items() if k!='entries'} for m in METHODS]
    assert rows[0]['initial']!=rows[1]['initial'] and rows[0]['first_rng']!=rows[1]['first_rng']
    return dict(index=i,hashes=[digest(p) for p in paths],cards=compact,detail=details,
                within=np.array(within).T.tolist(),shuffle=shuffle),z.transpose(0,1)


def cross(x):
    total=x.sum(0,dtype=torch.double)
    for v in x:
        v=v.double()
        diag=v@v.transpose(-2,-1)
        other=v@total.transpose(-2,-1)-diag
        yield dict(self=diag.tolist(),other=other.tolist())


def read(work,folder,model,part,g):
    tag=folder.name
    assert re.fullmatch('Energy97'+part.title()+'[a-z]',tag) and g in (0,2,4,6)
    assert (work/(tag+'.out')).read_text().splitlines()[-1]=='DONE'
    log=work/(tag+'.log')
    lines=log.read_text().splitlines()
    ids=schedule(part)
    assert [x for x in lines if x.startswith('HOST_RUN ')]==[
        f'HOST_RUN {tag} {g} {g+1} 2b21af59b17d7dd645db68b61eb457d396cfbf9f ca85061c5b88f49a4369e77dfc3857e8aa1e7bdf']
    for text in ('ENERGY_BEGIN','ENERGY_END'):
        assert sorted(x for x in lines if x.startswith(text+' '))==[
             f'{text} {r} {part} {START} {NETS}' for r in (0,1)]
    assert sorted((int(x.split()[1]),int(x.split()[2])) for x in lines if x.startswith('ENERGY_SAMPLE '))==[
        (r,i) for r in range(2) for i in ids]
    assert len(list(folder.glob('report-*.json')))==2*len(ids)
    assert len(list(folder.glob('vector-*.pt')))==len(ids)
    offset=locate_std(model)
    x=torch.empty((len(ids),2,3,DIM),dtype=torch.float32)
    rows=[]
    for j,i in enumerate(ids):
        row,y=summarize(folder,part,i)
        rows.append(row)
        x[j].copy_(y)
    for a,r in zip(rows,cross(x),strict=True):
        a.update(r)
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
