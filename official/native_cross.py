"""Diagnostic substitution of the learned action spread. Both donors already have the factor 0.5."""
from pathlib import Path
import sys, json, torch
import quiet_scale as old
import native_scale as new
from native_scale import digest,load,STD,CARDS,SEEDS,BANKS,EVAL,HERE,network,inputs,BASE,behavior,validate,identical
P='quietfive113'
Q='nativegdnah114'
CASES={f'cross{s}{w}114':(b,c,tuple(range(8)) if w=='all' else (3,))
       for b,c,s in [(P,Q,'old'),(Q,P,'new')] for w in ('all','four')}


def endpoint(root,name):
    assert name in CASES
    f=root/'isolate140'/name/'model_114000.pt'
    assert f.resolve()==root.resolve()/'isolate140'/name/f.name
    return f


def metadata(name):
    assert name in CASES
    return Path(name+'.json')


def stamp(name):
    b,c,j=CASES[name]
    assert new.CELLS[Q]==('gdna','h',114) and old.FACTORS[P]==.5
    inp={}
    for s,t in ((old,P),(new,Q)):
        f=s.metadata(t)
        assert digest(f)==digest(HERE/f.name)
        r=json.loads(f.read_bytes())
        assert all(r[k]==v for k,v in s.stamp(t).items()) and r['multiplier']==.5
        inp[t]=[digest(f),r['sha']]
    assert digest(HERE/'evaluate.py')==EVAL and CARDS==[0,0,1,0,1]
    return dict(name=name,network=b,noise=c,components=list(j),sources=inp,program=digest(Path(__file__)),
                gpu=CARDS,seeds=list(SEEDS),evaluation=EVAL,diagnostic_only=True)


def mix(state,name):
    b,c,j=CASES[name]
    x,y=state[b],state[c]
    assert set(x)==set(y) and x[STD].shape==y[STD].shape==(8,)
    assert all(torch.isfinite(t[STD]).all() and bool((t[STD]>0).all()) for t in (x,y))
    a={k:v.clone() for k,v in x.items()}
    a[STD][list(j)]=y[STD][list(j)]
    assert all(identical(a[k],x[k]) for k in a if k!=STD)
    assert all(float(a[STD][i])==float(state[c if i in j else b][STD][i]) for i in range(8))
    return a


def make(root,name,create=False):
    torch.manual_seed(140002)
    header=stamp(name)
    actors={}
    for s,t in ((old,P),(new,Q)):
        f=s.endpoint(root,t)
        assert digest(f)==header['sources'][t][1]
        src=load(f)
        assert src['diagnostic']==s.stamp(t)
        actors[t]=src['actor_state_dict']
        assert actors[t][STD].tolist()==json.loads(s.metadata(t).read_bytes())['changed']
    x,g,src=inputs(root,BASE)
    x=x[g['uniform']]
    assert len(x)==9600
    model=network(x)
    dest=endpoint(root,name)
    with torch.inference_mode():
        state=mix(actors,name)
        expected=dict(diagnostic=header,actor_state_dict=state)
        if create and not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as f:
                torch.save(expected,f)
        data=load(dest)
        validate(data,expected)
        a,u=behavior(model,x,actors[header['network']])
        b,v=behavior(model,x,data['actor_state_dict'])
        assert identical(u,v) and a['mean']==b['mean']
    return dict(**header,sha=digest(dest),inputs=src,n=len(x),before=a,after=b,
                changed=state[STD].tolist(),donors={k:v[STD].tolist() for k,v in actors.items()})


def job(root, host, name, seed, gpu):
    assert host == 'original' and seed in BANKS and gpu == CARDS[list(SEEDS).index(seed)]
    f = metadata(name)
    d = json.loads(f.read_bytes())
    assert digest(f)==digest(HERE/f.name)
    header = stamp(name)
    assert all(d[k] == v for k,v in header.items())
    path = endpoint(root, name)
    assert digest(path) == d['sha']
    model = load(path)
    assert model['diagnostic'] == header
    assert model['actor_state_dict'][STD].tolist() == d['changed']
    folder = root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt') == BANKS[seed]
    assert not any((folder/(name+t)).exists() for t in ('.json','-summary.json'))
    return folder, path, d['sha'], digest(f), BANKS[seed]


if __name__ == '__main__':
    torch.set_num_threads(2)
    root = Path(sys.argv[1])
    if len(sys.argv) == 6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv) == 4 and sys.argv[3] in ('create','check')
        print(json.dumps(make(root,sys.argv[2],sys.argv[3]=='create'),indent=2,allow_nan=False))
