"""Exchange only the eight action standard deviations in end-window evaluation copies."""
from pathlib import Path
import json,sys
import torch
from actor_audit import inputs,network
from five_banks import BANKS,BASE
from fixed_five import SEEDS
from noise_cross import behavior,validate
from noise_grid import EVAL
from policy_probe import STD,identical
from state_risk import digest,load
import pick_end_source
from pick_end_panel import label,ARMS,CODES,AGES

HERE=Path(__file__).resolve().parent
PLAN='25e450c03cec2f719ac3345b682908b22d99b22037f1e22f87d36634c6a4e25d'
LOCK='260322b049ece340d1ae082b2a1d23a8a10c417d4872d3f6a49ed4480cffb232'
CARDS=[0,0,1,0,1]
METHODS={k.lower():m for k,m in zip(CODES[:2],ARMS[:2],strict=True)}
GROUPS={'t':('wrr','rww')}
STAGES={g+str(a):tuple(f'lq{v}{a}' for v in values)
        for a in AGES for g,values in GROUPS.items()}
CELLS={k:(k[2],k[3],k[4],int(k[-2:])) for names in STAGES.values() for k in names}
assert len(CELLS)==4 and list(SEEDS)==list(BANKS)
assert METHODS==dict(w='wpick',r='mixed')


def naming(letter,a):
    return label(METHODS[letter],a)


def native(root,k,a):
    n=naming(k,a)
    p,r=pick_end_source.source(root,n)
    assert p.name==f'model_{a}000.pt' and digest(p)==r['sha']
    assert r['age']==a*1000 and r['entropy_on']==(a-90)*1000 and r['entropy_off']==0
    assert r['dataset']==METHODS[k] and r['copies'] is None
    f='pickLong118'+METHODS[k]+'90.json'
    assert r['receipt']==digest(HERE/f)
    assert json.loads((HERE/f).read_bytes())['actor']==r['parent']
    assert len(r['first'])==len(r['initial'])==2
    assert [pick_end_source.device(n,s) for s in SEEDS]==CARDS
    return p,r


def metadata(stage):
    assert stage in STAGES
    return Path('pickLateNoise118B'+stage+'.json')


def spec(key,actors,digests):
    i,j,h,a=CELLS[key]
    assert len({i,j,h})==2
    assert len({digests[t] for t in (i,j,h)})==2
    for t in (i,j,h):
        assert set(actors[t])==set(actors[i])
        v=actors[t][STD]
        assert v.dtype==actors[i][STD].dtype and v.shape==(8,) and v.isfinite().all() and (v>0).all()
    z={n:x.clone() for n,x in actors[i].items()}
    z[STD]=actors[h][STD].clone()
    z[STD][3]=actors[j][STD][3]
    assert not identical(actors[i][STD],z[STD])
    return dict(diagnostic=dict(key=key,labels=[naming(t,a) for t in (i,j,h)],
                                hashes=[digests[t] for t in (i,j,h)]),actor_state_dict=z)


def endpoint(root,key):
    *_,a=CELLS[key]
    p=root/'pickLateNoise118'/key/f'model_{a}000.pt'
    assert p.resolve()==root.resolve()/'pickLateNoise118'/key/p.name
    return p


def build(root,stage,save,cache=None):
    assert digest(HERE/'evaluate.py')==EVAL
    assert digest(HERE/'PICK_END_CN.md')==LOCK and digest(HERE/'PICK_LATE_NOISE_CN.md')==PLAN
    torch.manual_seed(118472)
    obs,sets,src=inputs(root,BASE)
    obs=obs[sets['uniform']]
    assert len(obs)==9600
    net=network(obs)
    jobs,probe={},{}
    cache={} if cache is None else cache
    a=int(stage[-2:])
    tags=sorted({t for k in STAGES[stage] for t in CELLS[k][:3]})
    for t in tags:
        if (t,a) not in cache:
            cache[t,a]=native(root,t,a)
    hashes={t:cache[t,a][1]['sha'] for t in tags}
    assert len(set(hashes.values()))==len(tags)
    actors={t:load(cache[t,a][0])['actor_state_dict'] for t in tags}
    with torch.inference_mode():
        for key in STAGES[stage]:
            left,j,h,_=CELLS[key]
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
            assert identical(mu,other)
            for l in range(8):
                assert identical(actors[j if l==3 else h][STD][l:l+1],clone[STD][l:l+1])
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
    assert d['design']==PLAN==digest(HERE/'PICK_LATE_NOISE_CN.md')
    assert d['stage']==stage and d['seeds']==list(SEEDS) and set(d['models'])==set(STAGES[stage])
    y=d['models'][key]
    path=endpoint(root,key)
    filehash=digest(path)
    raw=load(path)
    assert y==dict(**raw['diagnostic'],sha=filehash,gpu=CARDS)
    i,j,h,a=CELLS[key]
    assert y['key']==key and y['labels']==[naming(t,a) for t in (i,j,h)]
    assert raw['actor_state_dict'][STD].tolist()==d['probe'][key]['donated']
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(key+x)).exists() for x in ('.json','-summary.json'))
    assert len(filehash)==64 and filehash==y['sha']
    return folder,path,filehash,digest(meta),BANKS[seed]


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv)==4 and sys.argv[3] in ('create','check')
        print(json.dumps(build(root,sys.argv[2],sys.argv[3]=='create'),indent=2,allow_nan=False))
