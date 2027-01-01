"""Export named original-simulator continuations. Validate the full training file before selecting the actor."""
from pathlib import Path
import sys
import re
import json
import torch
from bend_scale import (digest, load, STD, SEEDS, BANKS, CARDS, EVAL, HERE,
                        inputs, BASE, network, behavior, validate, identical)
from fine_scale import KEY, RECORD, ORIGINAL

CATALOG='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
FULL='8a39d2abd3999ab73c34db2476849cddf303ce389b35826850f9a700589b4a90'
ARMS={"bn":[2,"base","28036e54cc0870effdc0652ecab89c4c865d5c8a201e0f4e153f73e062dda214","5e05b82eacd320ac3774aa6f9d94d129ab0c77ed3dc79ef302cff434eb452a91"],
      "gsn":[2,"rows","0bf5e953847371c10942b2fc154c98170671552b9988d60f8fa9e32cf67fa69e","c146f4dc979cf5e7f9e051562cb1fe8a85e8545a797383d1a71a58a41f443e5c"],
      "gdn":[4,"rows","328fd5ae01cccbf86e728241220530f6580d362ac495d2d8acbb2bbdb1f9a633","f8b7c85cd4eea1c36160ba1fe8764a3b94fdfeed0c9b38cd52e7910b63fbcfeb"],
      "gdp":[4,"rows","c107e78bbb01eb542d9d1459345382d6e41f0a3aca7fc00307fbb2f176c0dc66","c6556df9456d42a3a82cce88b5d7f1b0d87d173a34593624f35b6f0712450ad7"]}
LAUNCH={"gdn":"8825d5082f063cba9da84347cb9b9375cf32b3ec67833fd7ab4ab9afc477309e",
        "bn":"8653018ecd2cb1b7351eec1d8406bd40024a4b8eee81ad7a0dbc02d50784f5b3",
        "gsn":"54de2776cb8f1fa8e55f8ec9202a6aa8c805552fc389d55e61b7322f768fa250",
        "gdp":"8876b411a2c60aa78ea2bf6d19a683f0df112bf4a39ae627579e1c96e28fef90"}
SCALE={'n':1.,'h':.5}
AGES=(114,115,117,120)
CELLS={'native'+v+p+str(a):(v,p,a) for v in ARMS for p in SCALE for a in AGES}
assert len(CELLS)==32 and CARDS==[0,0,1,0,1]


def metadata(name):
    assert name in CELLS
    return Path(name+'.json')


def receipt(name):
    v,p,a=CELLS[name]
    return Path('source140'+v+str(a)+'.json')


def endpoint(root,name):
    v,p,a=CELLS[name]
    path=root/'official140'/name/f'model_{1000*a}.pt'
    assert path.resolve()==root.resolve()/'official140'/name/path.name
    return path


def hash64(v):
    assert isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v)


def certify(name,r):
    v,p,a=CELLS[name]
    ranks,method,code,reader=ARMS[v]
    assert set(r)==set('bank checkpoint code leg method parent run score screen sha_launch steps streams updates reader'.split())
    u=1000*a-113000
    assert r['run']==f'Clean{method.capitalize()}{v}GrowplainS96U7000'
    assert r['method']==method and r['score']=='-' and r['reader']==reader
    assert r['leg']==7000 and r['updates']==u and r['steps']==ranks*4096*32*u
    assert r['code']==code and r['parent']==ORIGINAL
    assert r['screen']==FULL and r['bank']==CATALOG
    assert r['sha_launch']==LAUNCH[v]
    c=r['checkpoint']
    hash64(c['sha'])
    assert c['iteration']==a*1000 and c['adam']==2260020+20*u and 0<c['lr']<1.
    assert 0<=c['tail']<=352 and (c['tail']<=350 if u==7000 else c['tail']%32==0)
    assert list(sorted(r['streams']))==[str(s) for s in range(96,96+ranks)]
    for row in r['streams'].values():
        assert row['last_lr']==c['lr'] and 0<row['min_lr']<=row['last_lr']<=row['max_lr']<1
        for x in ('lr_sha','rng','actions','weight','before_update','table','initial_rng'):
            hash64(row[x])
        assert len(row['first'])==3
        for f in row['first']: hash64(f)
    return c


def stamp(name):
    v,p,a=CELLS[name]
    f=receipt(name)
    assert digest(f)==digest(HERE/f.name)
    r=json.loads(f.read_bytes())
    c=certify(name,r)
    assert digest(HERE/'bendPoint113.json')==RECORD and digest(HERE/'evaluate.py')==EVAL
    return dict(program=digest(Path(__file__)),origin=RECORD,source=c['sha'],proof=digest(f),
                at=c['iteration'],arm=v,name=name,gpu=CARDS,seeds=list(SEEDS),
                multiplier=SCALE[p],evaluation=EVAL)


def source(root,name):
    header=stamp(name)
    r=json.loads(receipt(name).read_bytes())
    c=certify(name,r)
    m=root/'clean132'/'models'/(c['sha']+'.pt')
    assert digest(m)==header['source']
    state=load(m)
    assert state['iter']==c['iteration']
    for key in ('actor_state_dict','critic_state_dict'):
        assert int(state[key]['obs_normalizer.count'])==24117379072+r['steps']
        assert all(torch.isfinite(y).all() for y in state[key].values())
    opt=state['optimizer_state_dict']
    assert [int(x['step']) for x in opt['state'].values()]==[c['adam']]*45
    assert [g['lr'] for g in opt['param_groups']]==[c['lr']]
    return state['actor_state_dict'],header,r


def make(root,name,create=False):
    torch.manual_seed(140001)
    actor, header, training=source(root,name)
    mult=header['multiplier']
    x, sets, src=inputs(root, BASE)
    x=x[sets['uniform']]
    assert len(x)==9600
    model=network(x)
    dest = endpoint(root, name)
    with torch.inference_mode():
        state = {k:v.clone() for k,v in actor.items()}
        state[STD].mul_(mult)
        assert state[STD].shape == (8,) and torch.isfinite(state[STD]).all() and (state[STD]>0).all()
        expect = dict(diagnostic=header, actor_state_dict=state)
        if create and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as f:
                torch.save(expect, f)
        stored = load(dest)
        validate(stored, expect)
        a, u = behavior(model, x, actor)
        b, v = behavior(model, x, stored['actor_state_dict'])
        assert identical(u, v) and a['mean'] == b['mean']
        assert identical(actor[STD]*mult, stored['actor_state_dict'][STD])
    return dict(**header, sha=digest(dest), inputs=src, n=len(x), train=training,
                before=a, after=b, sigma=actor[STD].tolist(), changed=state[STD].tolist())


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
