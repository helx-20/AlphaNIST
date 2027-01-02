"""Match official and earlier data-based models at common test multipliers on card one."""
from pathlib import Path
import json
import sys
import torch
from bend_scale import (digest, load, STD, SEEDS, BANKS, CARDS, EVAL, HERE, original,
                        inputs, BASE, network, behavior, validate, identical)

KEY = 'b116bendw113'
ORIGINAL = 'f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5'
RECORD = 'eae231b42647b0276a4104cba56aab4997afd248c0fb699d5404356424373596'
import summit_source

PARENT='d09ca713921fc91fb99b824222a144db4e67f309d2cfd35e062d97ee436d34d4'
PILOT='3297e948703dd685334ad3a6fb7e829c580eda90eebe69dfcd140305350d6004'
SCALES={'n':1.,'h':.5,'f':.4}
GROUPS=('w113','p113','p120')
CASES={'fair'+v[0]+p+v[1:]:(v,p) for v in GROUPS for p in SCALES}
assert len(CASES)==9 and CARDS==[0,0,1,0,1]


def name(group,mode):
    k='fair'+group[0]+mode+group[1:]
    assert CASES[k]==(group,mode)
    return k


def prior(k,j):
    v,p=CASES[k]
    assert 0<=j<5
    if v=='w113' and CARDS[j]==1:
        return dict(n=KEY,h='quietfive113',f='finefour113')[p]
    if v[0]=='p' and p=='n' and j%2==1:
        return summit_source.key(97,int(v[1:]))
    return None


def metadata(k):
    assert k in CASES
    return Path(k+'.json')


def endpoint(root,k):
    v,_=CASES[k]
    f=root/'fair138'/k/f'model_{v[1:]}000.pt'
    assert f.resolve()==root.resolve()/'fair138'/k/f.name
    return f


def stamp(k):
    v,p=CASES[k]
    assert digest(HERE/'evaluate.py')==EVAL
    return dict(name=k,program=digest(Path(__file__)),base=v,factor=SCALES[p],at=int(v[1:])*1000,
                generation=KEY if v=='w113' else summit_source.key(97,int(v[1:])),evaluation=EVAL,
                device=1,requests=[s for j,s in enumerate(SEEDS) if prior(k,j) is None],seeds=list(SEEDS))


def checkpoint(root,group):
    if group=='w113':
        path,item=original.source(root,KEY)
        f=HERE/'bendPoint113.json'
        assert digest(f)==RECORD and json.loads(f.read_bytes())['training'][KEY]==item
        assert digest(path)==item['sha']==ORIGINAL
    else:
        assert group in ('p113','p120')
        a=int(group[1:])
        path,item=summit_source.source(root,summit_source.key(97,a))
        assert digest(path)==item['sha'] and item['parent']==PARENT and item['pilot']==PILOT
        assert item['entropy_off']==0 and item['entropy_on']==(a-97)*1000
        assert item['total']['steps']==(a-97)*262144000 and item['seeds']==[86,87]
    assert item['age']==int(group[1:])*1000
    return path,item


def make(root, name, create=False):
    torch.manual_seed(138277)
    header=stamp(name)
    path,training=checkpoint(root,header['base'])
    assert digest(path)==training['sha'] and training['age']==header['at']
    x, sets, src = inputs(root, BASE)
    x = x[sets['uniform']]
    assert len(x) == 9600
    model = network(x)
    actor = load(path)['actor_state_dict']
    mult = header['factor']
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
    return dict(**header, sha=digest(dest), inputs=src, n=len(x), source=training['sha'], proof=training['log'],
                before=a, after=b, sigma=actor[STD].tolist(), changed=state[STD].tolist())


def job(root, host, name, seed, gpu):
    assert host == 'original' and seed in BANKS and gpu==1 and prior(name,list(SEEDS).index(seed)) is None
    f = metadata(name)
    d = json.loads(f.read_bytes())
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
