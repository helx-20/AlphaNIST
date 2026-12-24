"""Static GP68 and GP84 actors with both the GP84 and GP85 standard deviations."""
import json,sys
from pathlib import Path
import torch
from actor_audit import network,inputs
from five_banks import BANKS,BASE
from fixed_five import SEEDS,verify
from noise_cross import behavior,validate
from policy_probe import STD,identical
from state_risk import digest,load
from tail_swap import swap

MODELS={
    68:('moreplain68','long69moreplain68.json','a195257236355983534b5001bd8e9238995e1b106f434d212485cd668701d88a'),
    69:('moreplain69','long69moreplain69.json','39c78a2b43ab7ae560c24982e5f255dd0f333c76085734a1d8165390fbe11fe9'),
    84:('s84plain84','steady84plain84.json','d50a4a3689300bddbda2634cb7ded18ff00d976d263d77ec135edf0736efa8a5'),
    85:('close85','plateau85.json','336ab0c82981d9a12419f7f351af4980cfed66388f24740eb5982a9dd8ddfd73')}
GPU=[0,0,1,0,1]
PAIRS={'t85a':(68,85),'t85b':(84,85),'t85c':(68,84)}
FILE=Path('plateauNoise85.json')
PIN=MODELS[85][2]


def original(root):
    from long69_source import source as a
    from steady_source import source as b
    from plateau_source import source as c
    jobs={}
    for age,get in zip(MODELS,(a,a,b,c),strict=True):
        k,f,sha=MODELS[age]
        assert digest(Path(f))==sha
        z=json.loads(Path(f).read_bytes())
        stamp=verify(z)
        model,d=get(root,k)
        assert z['machine']=='original' and z['at']==age*1000
        assert d==z['training'][k] and d['age']==age*1000 and d['sha']==digest(model)==z['totals'][k]['sha']
        assert model.name==f'model_{age}000.pt' and d['entropy_off']==1000*int(age in (69,85))
        assert d['entropy_on']+d['entropy_off']==1000*(age-(64 if age<=69 else 80 if age==84 else 84))
        assert [r['seed'] for r in z['records']]==list(SEEDS)
        assert [r['logs'][k]['gpu'] for r in z['records']]==GPU
        jobs[age]=(k,model,d,z)
    assert all(verify(t[3])==stamp for t in jobs.values())
    assert jobs[69][2]['parent']==jobs[68][2]['parent'] and jobs[85][2]['parent']==jobs[84][2]['sha']
    assert len(set(x[2]['sha'] for x in jobs.values()))==4
    return jobs


def checkpoint(root,key):
    a,_=PAIRS[key]
    return root/'plateauNoise85'/key/f'model_{a}000.pt'


def make(root,save,orig=None):
    if orig is None:
        orig=original(root)
    actors={a:load(path)['actor_state_dict'] for a,(_,path,_,_) in orig.items()}
    torch.manual_seed(75156)
    obs,sets,src=inputs(root,BASE)
    obs=obs[sets['uniform']]
    assert len(obs)==9600
    net=network(obs)
    jobs={}
    with torch.inference_mode():
        checks={a:behavior(net,obs,v) for a,v in actors.items()}
        probe={str(a):r[0] for a,r in checks.items()}
        for k,(a,b) in PAIRS.items():
            spec=dict(key=k,mean=a,scale=b,source_mean=orig[a][2]['sha'],source_scale=orig[b][2]['sha'],proof=PIN)
            expected=dict(diagnostic=spec,actor_state_dict=swap(actors[a],actors[b]))
            path=checkpoint(root,k)
            assert path.resolve()==root.resolve()/'plateauNoise85'/k/path.name
            if save and not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as stream:
                    torch.save(expected,stream)
            data=load(path)
            validate(data,expected)
            y=data['actor_state_dict']
            q,mu=behavior(net,obs,y)
            assert identical(mu,checks[a][1]) and q['mean']==checks[a][0]['mean']
            assert identical(y[STD],actors[b][STD]) and q['std']==checks[b][0]['std']
            assert q['raw']!=checks[a][0]['raw'] and not identical(y[STD],actors[a][STD])
            jobs[k]=dict(**spec,sha=digest(path),gpu=GPU)
            probe[k]=q
    return dict(basis=PIN,models=jobs,probe=probe,n=len(obs),inputs=src,
                sources={key:sha for _,(key,_,sha) in MODELS.items()})


def job(root,host,k,seed,gpu):
    assert host=='original' and k in PAIRS and seed in BANKS
    snap=json.loads(FILE.read_bytes())
    assert snap['basis']==digest(Path('plateau85.json'))==PIN
    d=snap['models'][k]
    assert (d['mean'],d['scale'])==PAIRS[k] and d['key']==k and d['proof']==PIN
    assert d['gpu']==GPU and gpu==GPU[SEEDS.index(seed)]
    folder=root/'fiveBanks'/str(seed)
    path=checkpoint(root,k)
    assert digest(path)==d['sha'] and digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(k+x)).exists() for x in ('.json','-summary.json'))
    return folder,path,d['sha'],digest(FILE),BANKS[seed]


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
        print(json.dumps(make(root,sys.argv[2]=='create'),indent=2,allow_nan=False))
