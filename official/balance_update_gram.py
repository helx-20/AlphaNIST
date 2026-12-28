"""Authenticate paired, restored 20-step updates and reduce vectors to cross-pool products."""
from pathlib import Path
from hashlib import sha256
import json,re,sys
import torch
import numpy as np
from dense_gram import digest,locate_std,TABLES,START,NETS
from balance_update import N,DIM,METHODS,schedule,STEPS,serial,perm_seed


def stamp(s):
    return isinstance(s,str) and re.fullmatch('[0-9a-f]{64}',s) is not None


def check(x,run,i,rank):
    assert (x['table'],x['index'],x['rank'],x['seed'])==(TABLES[0],i,rank,97000000+20*i+rank)
    assert x['nsteps']==STEPS==480 and x['rows']==4*N*32
    c=x['count']
    assert c[0]==0 and min(c)==0 and c[1]==sum(c[2:])==x['starts']-N
    assert N<=x['starts']<=N*(STEPS+1) and 0<x['slots']<=x['starts'] and x['sd']>0 and x['mass']>0
    assert 0<=x['failed']<=c[3]+c[4]
    assert x['projection']['columns']>x['projection']['dim']>0 and max(x['projection']['gap'])<.001
    assert set(x['scores'])==set(x['groups'])==set(METHODS)
    assert stamp(x['parameter']) and 1.e-6<x['lr']<.011
    groups=x['groups']
    assert all(len(t)==4 for t in groups.values())
    assert len({e['ids'] for z in groups.values() for e in z})==12
    orders={}
    norms=[]
    errors=[]
    for m in METHODS:
        items=groups[m]
        assert sum(v['failure'] for v in items)==x['failed']
        assert abs(sum(v['mass'] for v in items)/(x['mass']*x['rows'])-1)<1.e-10
        rates=[]
        for j,e in enumerate(items):
            assert stamp(e['ids']) and len(e['updates'])==2 and all(map(stamp,e['updates']))
            assert len(set(e['updates']))==2
            assert 0<e['mass']<N*32*2.8 and 0<=e['failure']<=N*32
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
    for k in ('initial','first_rng','resets'):
        assert a[k]!=b[k]
    for m in METHODS:
        for u,v in zip(a['groups'][m],b['groups'][m],strict=True):
            assert u['updates']==v['updates']
            for x,y in zip(u['records'],v['records'],strict=True):
                assert x['order']!=y['order'] and x['rates']==y['rates']


def summarize(folder,run,i):
    paths=[folder/f'report-{i}-{r}.json' for r in range(2)]
    reports=[json.loads(p.read_bytes()) for p in paths]
    rows=[v['measure'] for v in reports]
    file=folder/f'vector-{i}.pt'
    assert digest(file)==rows[0]['file'] and 'file' not in rows[1]
    z=torch.load(file,map_location='cpu',weights_only=True)
    assert z.shape==(3,DIM) and z.dtype==torch.float64 and torch.isfinite(z).all()
    cards=[]
    for rank,r in enumerate(reports):
        assert r['part']==run and r['actor']==START and r['network']==NETS
        x=rows[rank]
        u=check(x,run,i,rank)
        cards.append(dict(**{k:x[k] for k in ('initial','first_rng','resets','count','failed','mass','sd')},
                          projection=max(x['projection']['gap']),worst=u['worst']))
    mutual(rows)
    a=rows[0]
    w=a['moments']
    p,h,e=[np.array(w[k]) for k in ('order','dispersion','second')]
    assert p.shape==h.shape==e.shape==(3,) and p.min()>0 and h.min()>0
    np.testing.assert_allclose(p/2+h+z.square().sum(-1).numpy(),e,rtol=1e-10,atol=1e-17)
    return dict(index=i,hashes=[digest(p) for p in paths],cards=cards,vector=digest(file),**w,
                parameter=a['parameter'],lr=a['lr'],rates=u['rate']),z


def read(work,folder,model,part,g):
    tag=folder.name
    assert re.fullmatch('Delta97'+part.title()+'[a-z]',tag) and g in (0,2,4,6)
    assert (work/(tag+'.out')).read_text().splitlines()[-1]=='DONE'
    log=work/(tag+'.log')
    lines=log.read_text().splitlines()
    ids=schedule(part)
    assert [x for x in lines if x.startswith('HOST_RUN ')]==[
        f'HOST_RUN {tag} {g} {g+1} 2b21af59b17d7dd645db68b61eb457d396cfbf9f ca85061c5b88f49a4369e77dfc3857e8aa1e7bdf']
    for text in ('UPDATE_BEGIN','UPDATE_END'):
        assert sorted(x for x in lines if x.startswith(text+' '))==[
             f'{text} {r} {part} {START} {NETS}' for r in (0,1)]
    assert sorted((int(x.split()[1]),int(x.split()[2])) for x in lines if x.startswith('UPDATE_SAMPLE '))==[
        (r,i) for r in range(2) for i in ids]
    assert len(list(folder.glob('report-*.json')))==2*len(ids)
    assert len(list(folder.glob('vector-*.pt')))==len(ids)
    offset=locate_std(model)
    state=torch.load(model,map_location='cpu',weights_only=False)
    h=sha256()
    for k,v in state['actor_state_dict'].items():
        if not k.startswith('obs_normalizer.'):
            h.update(v.detach().contiguous().cpu().numpy().tobytes())
    opt=state['optimizer_state_dict']
    assert {int(x['step']) for x in opt['state'].values()}=={1680020}
    total=torch.zeros((3,DIM),dtype=torch.double)
    rows=[]
    for i in ids:
        row,y=summarize(folder,part,i)
        assert row['parameter']==h.hexdigest() and row['lr']==opt['param_groups'][0]['lr']
        rows.append(row)
        total+=y
    for row in rows:
        f=folder/f"vector-{row['index']}.pt"
        assert digest(f)==row['vector']
        m=torch.load(f,map_location='cpu',weights_only=True)
        row.update(self=(m@m.T).tolist(),other=(m@(total-m).T).tolist())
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
