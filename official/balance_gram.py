"""Authenticate pool receipts and compact actor-gradient cross products on the collection machine."""
from pathlib import Path
import json,re,sys
import torch
import numpy as np

from dense_gram import digest,locate_std,TABLES,START,NETS
from balance_meter import N,DIM,METHODS,schedule,STEPS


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
        assert set(x['scores'])==set(x['groups'])==set(METHODS)
        assert len({a['order'] for y in x['groups'].values() for a in y['entries']})==12
        for j in range(4):
            assert len({x['groups'][m]['entries'][j]['rng'] for m in METHODS})==1
        for j,m in enumerate(METHODS):
            y=x['groups'][m]
            assert 0<=y['fixed_error']<.001 and y['fixed_norm']>0 and y['fixed_within']>0
            assert len(y['entries'])==4 and min(y['within'])>0
            assert all(rows[0]['groups'][m][k]==y[k] for k in
                       ('within','fixed_within','fixed_mean_shift','fixed_norm','fixed_error','mean_sq'))
            np.testing.assert_allclose(z[j].double().square().sum(1).numpy(),y['mean_sq'],rtol=2e-6,atol=1e-14)
            np.testing.assert_allclose(np.mean(np.square([a['norm'] for a in y['entries']]),0),
                                       np.add(y['mean_sq'],y['within']),rtol=1e-9,atol=1e-12)
            assert sum(v['failure'] for v in y['entries'])==x['failed']
            assert abs(sum(v['mass'] for v in y['entries'])/(x['mass']*x['rows'])-1)<1e-10
            for a in y['entries']:
                assert a['std']>0 and 0<a['mass']<N*32*2.8 and 0<=a['gap']<.05
                if run=='pilot':
                    assert a['relative']<.01 and a['cosine']>.999
                else:
                    assert 'relative' not in a
            if not rank:
                within.append(y['within'])
        c={key:value for key,value in x.items() if key!='groups'}
        c['max_log_gap']=max(v['gap'] for y in x['groups'].values() for v in y['entries'])
        if run=='pilot':
            c['max_relative']=max(v['relative'] for y in x['groups'].values() for v in y['entries'])
            c['min_cosine']=min(v['cosine'] for y in x['groups'].values() for v in y['entries'])
        compact.append(c)
    details=[{k:t for k,t in rows[0]['groups'][m].items() if k!='entries'} for m in METHODS]
    assert rows[0]['initial']!=rows[1]['initial'] and rows[0]['first_rng']!=rows[1]['first_rng']
    return dict(index=i,hashes=[digest(p) for p in paths],cards=compact,detail=details,
                within=np.array(within).T.tolist()),z.transpose(0,1)


def cross(x):
    total=x.sum(0,dtype=torch.double)
    for v in x:
        v=v.double()
        diag=v@v.transpose(-2,-1)
        other=v@total.transpose(-2,-1)-diag
        yield dict(self=diag.tolist(),other=other.tolist())


def read(work,folder,model,part,g):
    tag=folder.name
    assert re.fullmatch('Group97'+part.title()+'[a-z]',tag) and g in (0,2,4,6)
    assert (work/(tag+'.out')).read_text().splitlines()[-1]=='DONE'
    log=work/(tag+'.log')
    lines=log.read_text().splitlines()
    ids=schedule(part)
    assert [x for x in lines if x.startswith('HOST_RUN ')]==[
        f'HOST_RUN {tag} {g} {g+1} 2b21af59b17d7dd645db68b61eb457d396cfbf9f ca85061c5b88f49a4369e77dfc3857e8aa1e7bdf']
    for text in ('GROUP_BEGIN','GROUP_END'):
        assert sorted(x for x in lines if x.startswith(text+' '))==[
             f'{text} {r} {part} {START} {NETS}' for r in (0,1)]
    assert sorted((int(x.split()[1]),int(x.split()[2])) for x in lines if x.startswith('GROUP_SAMPLE '))==[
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
