"""Read-only inference diagnostics at matched learned action noise, without training changes."""
from pathlib import Path
import json,sys
import torch
from actor_audit import inputs,network
from aim_panel import origin,label,LOCK
from five_banks import BANKS,BASE
from fixed_five import SEEDS
from noise_cross import behavior,validate
from noise_grid import EVAL
from policy_probe import STD,identical
from state_risk import digest,load
import solo_source

HERE=Path(__file__).resolve().parent
PLAN='f0821cec620a0bbe05e8e39f42fc6e2d5675b1f69dce9cb7ff26fe40a5a3b9cd'
CARDS=[0,0,1,0,1]
METHODS=dict(p='plain',e='baseredo',i='aimzero',j='aimstep',s='solostep',z='solozero')
AGES=(74,76,78,80)
STAGES={g+str(a):tuple('m93'+t+str(a) for t in group)
        for a in AGES for g,group in [('x',['jp','pj']),('b',['ip','ep']),('s',['sp','zp'])]
        if a<=76 or g!='s'}
CELLS={k:(k[3],k[4],int(k[-2:])) for names in STAGES.values() for k in names}
assert len(CELLS)==20 and list(SEEDS)==list(BANKS)


def naming(letter,a):
    assert a in AGES and letter in METHODS
    m=METHODS[letter]
    if letter in 'sz':
        assert a<=76
        return solo_source,solo_source.key(72,m,a)
    return origin(m,a),label(m,a)


def native(root,k,a):
    src,n=naming(k,a)
    p,r=src.source(root,n)
    assert p.name==f'model_{a}000.pt' and digest(p)==r['sha']
    assert r['age']==a*1000 and r['entropy_on']==((a-73)%4+1)*1000 and r['entropy_off']==0
    assert len(r['first'])==len(r['initial'])==2
    assert [src.device(n,s) for s in SEEDS]==CARDS
    assert [x['at'] for x in r['changes']]==[x for x in (64000,128000) if x<=r['entropy_on']*32]
    return p,r


def metadata(stage):
    assert stage in STAGES
    return Path('aimNoise93'+stage+'.json')


def spec(key,actors,digests):
    left,right,a=CELLS[key]
    assert left!=right and digests[left]!=digests[right]
    x,y=actors[left],actors[right]
    assert set(x)==set(y)
    for data in (x,y):
        v=data[STD]
        assert v.shape==(8,) and v.isfinite().all() and (v>0).all()
    assert x[STD].dtype==y[STD].dtype and not identical(x[STD],y[STD])
    z={n:(y[n] if n==STD else t).clone() for n,t in x.items()}
    return dict(diagnostic=dict(key=key,name=naming(left,a)[1],donor=naming(right,a)[1],
                               source=digests[left],noise=digests[right]),actor_state_dict=z)


def endpoint(root,key):
    i,j,a=CELLS[key]
    p=root/'aimNoise93'/key/f'model_{a}000.pt'
    assert p.resolve()==root.resolve()/'aimNoise93'/key/p.name
    return p


def build(root,stage,save,cache=None):
    assert digest(HERE/'evaluate.py')==EVAL
    assert digest(HERE/'AIM_TRAIN_CN.md')==LOCK and digest(HERE/'AIM_NOISE_CN.md')==PLAN
    torch.manual_seed(93261228)
    obs,sets,src=inputs(root,BASE)
    obs=obs[sets['uniform']]
    assert len(obs)==9600
    net=network(obs)
    jobs,probe={},{}
    cache={} if cache is None else cache
    a=int(stage[-2:])
    tags=sorted({t for k in STAGES[stage] for t in CELLS[k][:2]})
    for t in tags:
        if (t,a) not in cache:
            cache[t,a]=native(root,t,a)
    hashes={t:cache[t,a][1]['sha'] for t in tags}
    assert len(set(hashes.values()))==len(tags)
    actors={t:load(cache[t,a][0])['actor_state_dict'] for t in tags}
    with torch.inference_mode():
        for key in STAGES[stage]:
            left,right,_=CELLS[key]
            old,mu=behavior(net,obs,actors[left])
            expected=spec(key,actors,hashes)
            p=endpoint(root,key)
            if save and not p.exists():
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as f:
                    torch.save(expected,f)
            raw=load(p)
            validate(raw,expected)
            clone=raw['actor_state_dict']
            changed,other=behavior(net,obs,clone)
            assert identical(mu,other) and identical(actors[right][STD],clone[STD])
            assert old['mean']==changed['mean']
            jobs[key]=dict(**expected['diagnostic'],sha=digest(p),gpu=CARDS)
            probe[key]=dict(native=old,changed=changed,sigma=actors[left][STD].tolist(),donated=clone[STD].tolist())
    assert len({j['sha'] for j in jobs.values()}|set(hashes.values()))==len(jobs)+len(tags)
    return dict(stage=stage,program=digest(Path(__file__)),base=EVAL,design=PLAN,models=jobs,
                n=len(obs),inputs=src,seeds=list(SEEDS),probe=probe)


def job(root,host,key,seed,g):
    assert host=='original' and seed in BANKS and g==CARDS[SEEDS.index(seed)]
    stage,=[n for n,v in STAGES.items() if key in v]
    meta=metadata(stage)
    d=json.loads(meta.read_bytes())
    assert d['program']==digest(Path(__file__)) and d['base']==EVAL==digest(HERE/'evaluate.py')
    assert d['design']==PLAN==digest(HERE/'AIM_NOISE_CN.md')
    assert d['stage']==stage and d['seeds']==list(SEEDS) and set(d['models'])==set(STAGES[stage])
    y=d['models'][key]
    path=endpoint(root,key)
    h=digest(path)
    raw=load(path)
    assert y==dict(**raw['diagnostic'],sha=h,gpu=CARDS)
    left,right,a=CELLS[key]
    assert (y['key'],y['name'],y['donor'])==(key,naming(left,a)[1],naming(right,a)[1])
    assert raw['actor_state_dict'][STD].tolist()==d['probe'][key]['donated']
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(key+x)).exists() for x in ('.json','-summary.json'))
    return folder,path,h,digest(meta),BANKS[seed]


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv)==4 and sys.argv[3] in ('create','check')
        print(json.dumps(build(root,sys.argv[2],sys.argv[3]=='create'),indent=2,allow_nan=False))
