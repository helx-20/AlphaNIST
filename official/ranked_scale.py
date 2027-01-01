"""Export larger original-simulator pools with matched per-update row budgets. Validate the full training file before selecting the actor."""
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
ARMS={"gsza":[2,"rows","2e749f5e286a1be73abf38b81420cdb9eb7c351f5067a94f54a0d317bf828968","9beaff0fac540a3b71bfafd6fb7298b2b10c10d7c3882e399382cbb870ae8283"],
      "gdza":[4,"rows","e7269e6a068d04cf820b74ebfd897ff3996b87f37875b623d01f7d546de4b233","cffd79c302b1d21dd03b72f16c77be7910e37abd02060087873c260588fa407c"],
      "gqza":[8,"rows","dd42a5278142601e5b148e771f4a86af337de2c4ef81f5e4d74d5fa2fd6db1cc","b7d610d8b312c16e651b1bb2011c16dcd1d9a020ec6ef1faeb66f5d10cc4dd4e"],
      "gqna":[8,"rows","b3b09b4f0ae6f991a3589e1a1087dfb2c747b6ba3d5535bc89a6fed7f6ab24df","59594806e8330e07b77ba3d09a2380733de2b9e96a0a79cf9c20549ca4d1cd9b"]}
LAUNCH={"gqza":"b9a5330fd8bb241f5e0a9620f48cd245af6c6d8829948ace34dd5de848035af2",
        "gsza":"f54dc5b39404f8f43fc26d3fd0046f20e7b4b333e940180fa6012c7f421c3837",
        "gdza":"650f831911af83eea694aa98d32819e3da86df4b226e28aa4919f2e01fe49e4e",
        "gqna":"f1d2b34b3ee72ede5fcb22de8bae8bc68c23bc5ea1764dbbd5844281a6ccb055"}
SCALE={'n':1.,'h':.5}
AGES=(115,117,120)
CELLS={'wide'+v+p+str(a):(v,p,a) for v in ARMS for p in SCALE for a in AGES}
assert len(CELLS)==24 and CARDS==[0,0,1,0,1]


def metadata(name):
    assert name in CELLS
    return Path(name+'.json')


def receipt(name):
    v,p,a=CELLS[name]
    return Path('wideSource97'+v+str(a)+'.json')


def endpoint(root,name):
    v,p,a=CELLS[name]
    path=root/'wide97'/name/f'model_{1000*a}.pt'
    assert path.resolve()==root.resolve()/'wide97'/name/path.name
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
    assert list(sorted(r['streams'],key=int))==[str(s) for s in range(96,96+ranks)]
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
    torch.manual_seed(970252)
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
