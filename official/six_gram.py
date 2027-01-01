"""Verify pooled data, inclusion probabilities, random offsets, replay lineage, gradients and vector norms."""
from pathlib import Path
from hashlib import sha256
import json,re,sys
import torch
import numpy as np

from six_select import ACTOR as START,NETS,TABLE,RATIO,CODE,probabilities,choose
from six_meter import N,DIM,STEPS,ARMS,LABELS,schedule,serial,sequence
from clock_index import COIN
from shuffle_replay import perm_seed
from energy_select import scatter


def digest(path):
    h=sha256()
    with path.open('rb') as src:
        for b in iter(lambda:src.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()


def locate_std(model):
    assert digest(model)==START
    state=torch.load(model,map_location='cpu',weights_only=False)
    actor=state['actor_state_dict']
    params=[(k,v) for k,v in actor.items() if not k.startswith('obs_normalizer.')]
    opt=state['optimizer_state_dict']
    assert state['iter']==112000 and len(opt['param_groups'])==1
    assert all(v.shape==opt['state'][idx]['exp_avg'].shape and v.shape==opt['state'][idx]['exp_avg_sq'].shape
               for (k,v),idx in zip(params,opt['param_groups'][0]['params']))
    keys=[k for k,_ in params]
    assert keys.count('distribution.std_param')==1
    i=keys.index('distribution.std_param')
    assert params[i][1].shape==(8,) and sum(v.numel() for k,v in params)==DIM
    return sum(v.numel() for k,v in params[:i])


def archive(p,i,rank,ticks,parent):
    assert p['index']==i and p['rank']==rank and p['nsteps']==ticks
    assert p['seed']==97000000+20*i+rank and p['coin']==COIN+p['seed'] and p['table']==TABLE
    assert all(stamp(p[k]) for k in ('initial','material','first_rng','resets','events'))
    cnt=p['count']
    assert len(cnt)==5 and min(cnt)==cnt[0]==0 and cnt[1]==sum(cnt[2:])==p['starts']-N
    z=p['recovery']
    assert z['adaptive'] and z['max_error']<1e-4
    assert z['entered']+p['left']==z['count']==p['from_warm']+p['from_batch']
    assert 0<z['count']<=p['available']<=cnt[1]
    assert 0<z['back_to_regular']<=cnt[1]
    assert 0<p['valid']<=z['unique']<=262144
    moves=np.array(z['moves'])
    assert moves.shape==(3,2,2) and moves.min()>=0 and moves.sum()<=z['entered']
    if parent is None:
        assert stamp(p['frozen']) and p['prefix']==0 and p['loaded'] is None
        assert p['from_warm']==0 and p['valid']<=p['seen']<=262144
    else:
        assert p['loaded']==parent['frozen'] and p['prefix']==parent['nsteps']
        assert p['from_warm']>0 and p['material']==parent['material']
        segment=np.asarray(p['segment'])
        assert segment.shape==(2,4) and segment.min()>=0 and segment[:,0].sum()==128*N
        assert segment[:,2:].sum()==p['failed'] and np.all(segment[:,1:].sum(1)<=segment[:,0])


def stamp(x):
    return isinstance(x,str) and re.fullmatch('[0-9a-f]{64}',x) is not None


def base(v,i,r,ticks,m):
    seed=97000000+20*i+r
    assert (v['mode'],v['index'],v['rank'],v['ticks'],v['seed'],v['table'])==(m,i,r,ticks,seed,TABLE)
    for key in ('initial','material','first_rng','resets','ids','corrected'):
        assert stamp(v[key])
    z=v['count']
    assert len(z)==5 and min(z)==z[0]==0 and z[1]==sum(z[2:])==v['starts']-N
    assert N<v['starts']<=N*(ticks+1) and 0<v['slots']<=v['starts']
    assert not any(k in v for k in ('coin','recovery','loaded','prefix'))


def measured(v,i,r,part,m):
    base(v,i,r,STEPS,m)
    assert stamp(v['parameter']) and 1e-6<v['lr']<.011
    q=v['power']
    assert q['shuffle']==scatter(q['row_square'],q['mean_square'],32*N)>0
    b=v['gradient']
    assert b['std']>0 and 0<b['mass']<N*32*2.8 and 0<=b['gap']<.05 and 0<=v['direct']<.01
    if part=='pilot':
        assert b['relative']<.01 and b['cosine']>.999
    else:
        assert 'relative' not in b
    assert 0<v['max_weight']<2.8 and 0<=b['failure']<=sum(v['count'][3:])
    assert .125<=v['qmin']<=v['qmax']<=1.
    assert len(set(v['updates']))==2 and all(stamp(x) for x in v['updates'])
    assert 0<v['order_noise']<=2*v['update_square']
    tmp=v['permutations']
    records=tmp['records']
    assert len(records)==2+(part=='pilot') and len({x['normalization'] for x in records})==1
    for pos,d in enumerate(records):
        assert d['seed']==perm_seed(serial(i),r,pos%2) and d['step']==2240020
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


def validate_pool(folder,i,r,a):
    pool=a['pool']
    rows=a['rows']
    assert tuple(pool['sequence'])==sequence(i)
    assert pool['nsteps']==STEPS==480 and pool['rows']==4*N*32
    path=folder/f'features-{i}-{r}.pt'
    assert digest(path)==pool['features']
    f=torch.load(path,weights_only=True,map_location='cpu')
    assert f.shape==(4*N,11) and f.dtype==torch.double and torch.isfinite(f).all()
    x=f.numpy()
    mass,s,t,mx,fail,*pi,fm=x.T
    c=pi[1]
    assert np.array_equal(fail,np.round(fail)) and 0<=fail.min()<=fail.max()<=32
    assert np.all((fm>=0)&(fm<=mx*fail)&(fm<=mass))
    assert fail.sum()==pool['failed']<=sum(pool['count'][3:])
    np.testing.assert_allclose(mass.mean()/32,pool['mass'],rtol=1e-12)
    def check_stats(mean,sd,ids):
        n=len(ids)*32
        m=s[ids].sum()/n
        z=np.sqrt((t[ids].sum()-m*m*n)/(n-1))
        np.testing.assert_allclose([mean,sd],[m,z],rtol=2e-6,atol=3e-8)
    check_stats(pool['mean'],pool['sd'],np.arange(len(f)))
    probs,meta=probabilities(x[:,:3].copy(),mx.copy())
    for m,y in zip(ARMS[1:],pi,strict=True):
        np.testing.assert_allclose(probs[m],y,atol=3e-7,rtol=3e-7)
        probs[m]=y
    for j in ('mean_floor','certificate'):
        np.testing.assert_allclose(meta[j],pool[j],atol=1e-10)
    for m in ARMS:
        np.testing.assert_allclose(meta['predicted'][m],pool['predicted'][m],atol=1e-9)
        np.testing.assert_allclose(meta['share'][m],pool['share'][m],atol=1e-9)
    ids,selector,u=choose(i,r,probs)
    assert selector==pool['selector'] and u==pool['offset']
    np.testing.assert_allclose(c@x[:,1:2],.25*x[:,1:2].sum(0),rtol=1e-10,atol=1e-8)
    for m in ARMS:
        row=rows[m]
        y=ids[m]
        assert len(y)==N and sha256(y.astype('<i8').tobytes()).hexdigest()==row['ids']
        for k in ('index','rank','seed','table','material','count','initial','first_rng','resets','starts','slots'):
            assert pool[k]==row[k]
        q=probs[m]
        assert np.min(q)>=.125 and np.max(q)<=1. and abs(q.sum()-N)<1.e-8
        assert np.max(mx/(4*q))<=2.790001
        assert row['qmin']==q.min() and row['qmax']==q.max()
        z=row['gradient']
        assert z['failure']==int(fail[y].sum())
        check_stats(z['mean'],z['std'],y)
        np.testing.assert_allclose([row['initial_mass'],row['before'],row['expected_fail']],
                                   [mass[y].sum(),fm[y].sum(),q@fail],rtol=1e-11)
        a1=.25/q[y]
        np.testing.assert_allclose([z['mass'],row['after'],row['max_weight']],
                                   [a1@mass[y],a1@fm[y],max(a1*mx[y])],rtol=1e-7)
    return pool


def summarize(folder,part,i):
    paths=[folder/f'report-{i}-{r}.json' for r in (0,1)]
    reports=[json.loads(p.read_bytes()) for p in paths]
    dst=folder/f'vector-{i}.pt'
    assert reports[1]['file'] is None and reports[0]['file']==digest(dst)
    v=torch.load(dst,weights_only=True,map_location='cpu')
    assert v.dtype==torch.double and v.shape==(3,len(ARMS),DIM) and torch.isfinite(v).all()
    cards=[]
    for r,a in enumerate(reports):
        assert (a['part'],a['actor'],a['network'])==(part,START,NETS)
        validate_pool(folder,i,r,a)
        item=a['rows']
        assert set(item)==set(ARMS)
        for j,m in enumerate(ARMS):
            x=item[m]
            measured(x,i,r,part,m)
            z=x['gradient']['norm']
            assert len(z)==2 and min(z)>0
            np.testing.assert_allclose(v[1,j].norm().item(),z[1],rtol=1e-9,atol=1e-14)
            assert abs(v[0,j].norm().item()-z[0])<=v[0,j].norm().item()*x['direct']+1e-10
            np.testing.assert_allclose(v[2,j].square().sum().item()+x['order_noise']/2,
                                       x['update_square'],rtol=1e-10,atol=1e-17)
        row={m:compact(item[m]) for m in ARMS}
        for k in ('first_rng','parameter','lr','orders','material'):
            assert all(row[m][k]==row['R'][k] for m in ARMS)
        for k in ('initial','resets'):
            assert len({row[m][k] for m in ARMS})==1
        cards.append(row)
    assert reports[0]['pool']['selector']!=reports[1]['pool']['selector']
    assert reports[0]['pool']['offset']!=reports[1]['pool']['offset']
    assert all(cards[0][m]['ids']!=cards[1][m]['ids'] for m in ARMS)
    for m in ARMS:
        for k in ('updates','order_noise','update_square','parameter','lr','schedule'):
            assert cards[0][m][k]==cards[1][m][k],k
        for k in ('initial','first_rng','orders'):
            assert cards[0][m][k]!=cards[1][m][k]
        for a,b in zip(*(s['rows'][m]['permutations']['records'] for s in reports),strict=True):
            for k in ('actor','critic','normalization'):
                assert a[k]==b[k]
    from six_noise import verify
    pools=[a['pool'] for a in reports]
    return dict(index=i,hashes=[digest(p) for p in paths],cards=cards,pools=pools,noise=verify(pools,v),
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
    assert re.fullmatch('Six97'+part.title()+'[a-z]',tag) and g in (0,2,4,6)
    assert (work/(tag+'.out')).read_text().splitlines()[-1]=='DONE'
    log=work/(tag+'.log')
    lines=log.read_text().splitlines()
    donor,ticks,ids=schedule(part,g)
    warm=[json.loads((folder/f'warm-{r}.json').read_bytes()) for r in (0,1)]
    for r,z in enumerate(warm):
        archive(z,donor,r,ticks,None)
    assert warm[0]['frozen']!=warm[1]['frozen']
    assert [x for x in lines if x.startswith('HOST_RUN ')]==[
        f'HOST_RUN {tag} {g} {g+1} 2b21af59b17d7dd645db68b61eb457d396cfbf9f {CODE}']
    for text in ('SIX_BEGIN','SIX_END'):
        assert sorted(x for x in lines if x.startswith(text+' '))==[
             f'{text} {r} {part} {START} {NETS}' for r in (0,1)]
    assert sorted((int(x.split()[1]),int(x.split()[2])) for x in lines if x.startswith('SIX_SAMPLE '))==[
        (r,i) for r in range(2) for i in ids]
    assert len(list(folder.glob('report-*.json')))==2*len(ids)
    assert len(list(folder.glob('vector-*.pt')))==len(ids)
    assert len(list(folder.glob('features-*.pt')))==2*len(ids)
    offset=locate_std(model)
    assert offset==622976
    x=torch.empty((len(ids),3,len(ARMS),DIM),dtype=torch.double)
    rows=[]
    for j,i in enumerate(ids):
        row,y=summarize(folder,part,i)
        for r,p in enumerate(row['pools']):
            archive(p,i,r,STEPS,warm[r])
        rows.append(row)
        x[j].copy_(y)
    for a,r in zip(rows,cross(x),strict=True):
        a.update(r)
    cards=[v for y in rows for v in y['cards']]
    for k in ('parameter','lr'):
        assert len({v['R'][k] for v in cards})==1
    for k in ('initial','first_rng','resets'):
        assert all(len({b[m][k] for b in cards})==2*len(ids) for m in ARMS)
    assert len({s for b in cards for s in b['R']['orders']})==4*len(ids)
    return dict(part=part,methods=ARMS,labels=LABELS,actor=START,network=NETS,raw_log=digest(log),
                gpu=[g,g+1],tag=tag,size=DIM,offset=offset,ratio=RATIO,table=TABLE,warm=warm,code=CODE,rows=rows)


if __name__=='__main__':
    torch.set_num_threads(3)
    work,folder,model,part,g,out=sys.argv[1:]
    data=read(Path(work),Path(folder),Path(model),part,int(g))
    with open(out,'x') as file:
        json.dump(data,file,sort_keys=True,separators=(',',':'),allow_nan=False)
        file.write('\n')
    print(part,len(data['rows']),digest(Path(out)))
