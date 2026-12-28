"""Audit archived warm-up/paired measurements and retain sums for all paired leave-one estimates."""
from pathlib import Path
import json,re,sys
import torch
import numpy as np

from dense_gram import digest,locate_std,TABLES,START,NETS
from cache_meter import N,DIM,STEPS,ARMS,LABELS,schedule,serial,COIN
from shuffle_replay import perm_seed
from energy_select import scatter


def stamp(x):
    return isinstance(x,str) and re.fullmatch('[0-9a-f]{64}',x) is not None


def base(v,i,r,ticks,m,donor=None):
    seed=97000000+20*i+r
    assert (v['mode'],v['index'],v['rank'],v['ticks'],v['seed'],v['table'])==(m,i,r,ticks,seed,TABLES[1])
    for key in ('initial','initial_slots','material','action','first_rng','resets'):
        assert stamp(v[key])
    z=v['count']
    assert len(z)==5 and min(z)==z[0]==0 and z[1]==sum(z[2:])==v['starts']-N
    assert N<v['starts']<=N*(ticks+1) and 0<v['slots']<=v['starts']
    if m=='M':
        assert not any(k in v for k in ('coin','recovery','loaded','prefix'))
        return
    h=v['recovery']
    assert v['coin']==COIN+seed and stamp(v['events'])
    assert 0<h['count']==v['from_warm']+v['from_batch']<=v['available']<=z[1]
    assert 0<=h['entered']==h['count']-v['left'] and 0<=v['left']<=N
    assert 0<h['back_to_regular']<=h['entered'] and h['width']>73
    assert 0<=h['max_error']<1e-4 and h['count']<=h['offset_sum']<=342*h['count']
    assert min(v['from_warm'],v['from_batch'])>=0 and 0<v['valid']<=262144
    if m=='warm':
        assert (v['from_warm'],v['prefix'],v['loaded'])==(0,0,None)
        assert v['valid']<=v['seen']<=min(v['slots'],z[3]) and stamp(v['frozen'])
    else:
        assert m=='MR' and v['loaded']==donor['frozen'] and v['prefix']==donor['ticks']
        assert h['width']==donor['recovery']['width'] and v['material']==donor['material']


def measured(v,i,r,part,m,warm):
    base(v,i,r,STEPS,m,warm)
    assert v['material']==warm['material'] and stamp(v['parameter']) and 1e-6<v['lr']<.011
    q=v['power']
    assert q['shuffle']==scatter(q['row_square'],q['mean_square'],32*N)>0
    b=v['gradient']
    assert b['std']>0 and 0<b['mass']<N*32*2.8 and 0<=b['gap']<.05 and 0<=v['direct']<.01
    if part=='pilot':
        assert b['relative']<.01 and b['cosine']>.999
    else:
        assert 'relative' not in b
    seg=np.asarray(v['segment'])
    assert seg.shape==(2,4) and seg.min()>=0 and np.issubdtype(seg.dtype,np.integer)
    assert seg[:,0].sum()==32*N and (seg[:,1:].sum(1)<=seg[:,0]).all()
    assert seg[:,2:].sum()==b['failure'] and (seg[:,1:].sum(0)<=v['count'][2:]).all()
    if m=='M':
        assert not seg[1].any()
    else:
        assert seg[1,0]<=32*v['recovery']['entered']
    assert len(set(v['updates']))==2 and all(stamp(x) for x in v['updates'])
    assert 0<v['order_noise']<=2*v['update_square']
    tmp=v['permutations']
    records=tmp['records']
    assert len(records)==2+(part=='pilot') and len({x['normalization'] for x in records})==1
    for pos,d in enumerate(records):
        assert d['seed']==perm_seed(serial(i),r,pos%2) and d['step']==1680020
        assert len(d['rates'])==20 and all(1e-6<x<.011 for x in d['rates'])
        assert all(stamp(d[k]) for k in ('order','actor','critic','normalization'))
    assert records[0]['order']!=records[1]['order']
    if part=='pilot':
        u=tmp['repeat']
        assert u['rates'] and 0<=u['relative']<1e-4 and 0<=u['peak']<1.
        assert u['identical']==(records[0]==records[2]) and records[0]['order']==records[2]['order']
        assert records[0]['rates']==records[2]['rates']
    else:
        assert tmp['repeat'] is None


def compact(v):
    row={k:x for k,x in v.items() if k!='permutations'}
    y=v['permutations']
    row['orders']=[d['order'] for d in y['records'][:2]]
    row['repeat']=y['repeat']
    row['schedule']=[d['rates'] for d in y['records'][:2]]
    return row


def summarize(folder,part,i,warm):
    paths=[folder/f'report-{i}-{r}.json' for r in (0,1)]
    reports=[json.loads(p.read_bytes()) for p in paths]
    dst=folder/f'vector-{i}.pt'
    assert reports[1]['file'] is None and reports[0]['file']==digest(dst)
    v=torch.load(dst,weights_only=True,map_location='cpu')
    assert v.dtype==torch.double and v.shape==(3,2,DIM) and torch.isfinite(v).all()
    cards=[]
    for r,a in enumerate(reports):
        assert (a['part'],a['actor'],a['network'])==(part,START,NETS)
        item=a['rows']
        assert set(item)==set(ARMS)
        for j,m in enumerate(ARMS):
            x=item[m]
            measured(x,i,r,part,m,warm[r])
            z=x['gradient']['norm']
            assert len(z)==2 and min(z)>0
            np.testing.assert_allclose(v[1,j].norm().item(),z[1],rtol=1e-9,atol=1e-14)
            assert abs(v[0,j].norm().item()-z[0])<=v[0,j].norm().item()*x['direct']+1e-10
            np.testing.assert_allclose(v[2,j].square().sum().item()+x['order_noise']/2,
                                       x['update_square'],rtol=1e-10,atol=1e-17)
        row={m:compact(item[m]) for m in ARMS}
        for k in ('first_rng','initial','initial_slots','action','parameter','lr','orders','material'):
            assert row['M'][k]==row['MR'][k]
        cards.append(row)
    for m in ARMS:
        for k in ('updates','order_noise','update_square','parameter','lr','schedule'):
            assert cards[0][m][k]==cards[1][m][k],k
        for k in ('initial_slots','first_rng','orders'):
            assert cards[0][m][k]!=cards[1][m][k]
        for a,b in zip(*(s['rows'][m]['permutations']['records'] for s in reports),strict=True):
            for k in ('actor','critic','normalization'):
                assert a[k]==b[k]
    return dict(index=i,hashes=[digest(p) for p in paths],cards=cards,
                shuffle=[sum(c[m]['power']['shuffle'] for c in cards)/4 for m in ARMS],
                order=[cards[0][m]['order_noise'] for m in ARMS],vector=reports[0]['file']),v


def cross(x):
    total=x.sum(0,dtype=torch.double)
    for v in x:
        v=v.double()
        diag=v@v.transpose(-2,-1)
        other=v@total.transpose(-2,-1)-diag
        yield dict(self=diag.tolist(),other=other.tolist())


def read(work,folder,model,part,g):
    tag=folder.name
    assert re.fullmatch('Cache97'+part.title()+'[a-z]',tag) and g in (0,2,4,6)
    assert (work/(tag+'.out')).read_text().splitlines()[-1]=='DONE'
    log=work/(tag+'.log')
    lines=log.read_text().splitlines()
    donor,ticks,ids=schedule(part)
    assert [x for x in lines if x.startswith('HOST_RUN ')]==[
        f'HOST_RUN {tag} {g} {g+1} 2b21af59b17d7dd645db68b61eb457d396cfbf9f ca85061c5b88f49a4369e77dfc3857e8aa1e7bdf']
    for text in ('CACHE_BEGIN','CACHE_END'):
        assert sorted(x for x in lines if x.startswith(text+' '))==[
             f'{text} {r} {part} {START} {NETS}' for r in (0,1)]
    assert sorted((int(x.split()[1]),int(x.split()[2])) for x in lines if x.startswith('CACHE_SAMPLE '))==[
        (r,i) for r in range(2) for i in ids]
    assert len(list(folder.glob('report-*.json')))==2*len(ids)
    assert len(list(folder.glob('vector-*.pt')))==len(ids)
    paths=[folder/f'warm-{r}.json' for r in (0,1)]
    warm=[json.loads(p.read_bytes()) for p in paths]
    for r,t in enumerate(warm):
        base(t,donor,r,ticks,'warm')
    assert warm[0]['frozen']!=warm[1]['frozen']
    assert sorted(x for x in lines if x.startswith('CACHE_WARM '))==[
        'CACHE_WARM {} {} {}'.format(r,d['valid'],d['frozen']) for r,d in enumerate(warm)]
    offset=locate_std(model)
    x=torch.empty((len(ids),3,2,DIM),dtype=torch.double)
    rows=[]
    for j,i in enumerate(ids):
        row,y=summarize(folder,part,i,warm)
        rows.append(row)
        x[j].copy_(y)
    for a,r in zip(rows,cross(x),strict=True):
        a.update(r)
    cards=[v for y in rows for v in y['cards']]
    for k in ('parameter','lr'):
        assert len({v['M'][k] for v in cards})==1
    for k in ('initial_slots','first_rng','action'):
        assert len({b['M'][k] for b in cards}|{t[k] for t in warm})==2*(len(ids)+1)
    assert len({s for b in cards for s in b['M']['orders']})==4*len(ids)
    return dict(part=part,methods=ARMS,labels=LABELS,actor=START,network=NETS,raw_log=digest(log),
                gpu=[g,g+1],tag=tag,size=DIM,offset=offset,warm=warm,origin=[digest(p) for p in paths],rows=rows)


if __name__=='__main__':
    torch.set_num_threads(3)
    work,folder,model,part,g,out=sys.argv[1:]
    data=read(Path(work),Path(folder),Path(model),part,int(g))
    with open(out,'x') as file:
        json.dump(data,file,sort_keys=True,separators=(',',':'),allow_nan=False)
        file.write('\n')
    print(part,len(data['rows']),digest(Path(out)))
