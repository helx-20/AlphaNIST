"""Create strictly mean-action copies. Native samples are drawn only to advance the original random stream."""
from pathlib import Path
import json
import sys
import torch
from actor_audit import inputs,network
from noise_cross import behavior,validate
from noise_grid import EVAL
from dose_source import BASE,BANKS,CARDS,SEEDS,STD,identical
from mean_entry import use_mean
from state_risk import load,digest
import pick_long_panel as original
import road_source as road
import seven_panel as seven
import wpick_source as first


HERE=Path(__file__).resolve().parent
PLANS={'MEAN_PLAN_CN.md':'4ba6e46a555604533f4634e837838fb0d50b971e8ad7d32e176880cd39235717',
       'mean_entry.py':'ee7df4821862f99c7f02eb44cf7626095cc9fe944992ad20a11ce751b1df6711',
       'mean_only.py':'4cdd130d29e6ef9dca8ccf6058c8ef89419a02b60f84f99c233b751df58b9d65',
       'road_source.py':'578c9c481618bc5ee5cac48b2143d9762fc0aefdc243a7994669e8e5a9c08f1b',
       'pick_long_panel.py':'dd043c9377052e56bcb60edc2cb7c32bfa4a96eaaaf66f071837c08b74a1d972',
       'wpick_source.py':'bb35bf8255cc144c24568b789ea05271c525b9637a735046a9a7cbb2c49de445',
       'pick_long_source.py':'ab1f1cf4b0437fc6a58cf04c99ead23b01510f77253dc1322399a7d36e7ab5ce',
       'clock_panel.py':'b61ac254f8d330dbaac39f5765db149dae2d0993cb955b6c77a08c3d82632579',
       'seven_panel.py':'2bf3fba6a2f9a28998e48d67b04d5841c87b92f7cede96c4c6b33810990ff100'}
STAGES=('A92','W85','W86','A100','A108','A116','W88','W90')
ARMS={'W':'wpick','A':'stepwise'}
CELLS={'mz'+m.lower():m for m in STAGES}
MULT=0
assert CARDS==[0,0,1,0,1] and tuple(BANKS)==tuple(SEEDS)


def native(stage):
    assert stage in STAGES
    a=int(stage[1:])
    if stage[0]=='W':
        if a<=86:
            return first.key(84,'wpick',a),first
        return original.at(a,'wpick')
    if a<=100:
        return seven.at(a,'A')
    return road.key(a-4,'stepwise',a),road


def label(stage):
    return native(stage)[0]


def key(stage):
    name='mz'+stage.lower()
    assert CELLS[name]==stage
    return name


def evaluation(key,seed):
    assert key in CELLS and seed in SEEDS
    return key


def metadata(key):
    return Path('meanEval122'+CELLS[key]+'.json')


def endpoint(root,key):
    assert key in CELLS
    dest=root/'meanEval122'/key/f'model_{key[3:]}000.pt'
    assert dest.resolve()==root.resolve()/'meanEval122'/key/dest.name
    return dest


def spec(key,actor,sha):
    name=label(CELLS[key])
    out={k:v.clone() for k,v in actor.items()}
    sigma=out[STD]
    assert sigma.shape==(8,) and torch.isfinite(sigma).all() and (sigma>0).all()
    return dict(diagnostic=dict(key=key,name=name,source=sha,multiplier=MULT,mean_only=True),actor_state_dict=out)


def stamp(key):
    m=CELLS[key]
    plan='MEAN_PLAN_CN.md'
    assert all(digest(HERE/k)==v for k,v in PLANS.items())
    assert digest(HERE/plan)==PLANS[plan] and digest(HERE/'evaluate.py')==EVAL
    return dict(collector=digest(Path(original.__file__)),design=PLANS[plan],base=EVAL,
                program=digest(Path(__file__)),seeds=list(SEEDS),stage=m)


def make(root,m,save):
    torch.manual_seed(118906)
    key='mz'+m.lower()
    diag=stamp(key)
    name,lib=native(m)
    path,train=lib.source(root,name)
    a=int(m[1:])
    assert train['age']==a*1000 and not train['entropy_off']
    assert train['entropy_on']==(4000 if m[0]=='A' else (1000 if m=='W85' else 2000))
    assert digest(path)==train['sha'] and path.name==f'model_{a}000.pt'
    assert train.get('dataset','plain')==ARMS[m[0]]
    if a<=86:
        assert train['parent']=='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
    if m[0]=='W' and a>86:
        assert train['receipt']==digest(HERE/f"pickLong118{ARMS[m[0]]}{a-2}.json")
    assert [lib.device(name,k) for k in SEEDS]==CARDS
    x,sets,src=inputs(root,BASE)
    x=x[sets['uniform']]
    assert len(x)==9600
    policy=network(x)
    actor=load(path)['actor_state_dict']
    dest=endpoint(root,key)
    with torch.inference_mode():
        expect=spec(key,actor,train['sha'])
        if save and not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as f:
                torch.save(expect,f)
        stored=load(dest)
        validate(stored,expect)
        aug=stored['actor_state_dict']
        a,u=behavior(policy,x,actor)
        b,v=behavior(policy,x,aug)
        assert identical(u,v) and a==b and identical(actor[STD],aug[STD])
        hook=policy.register_forward_hook(use_mean,with_kwargs=True)
        parts=[]
        try:
            for z in x.split(512):
                out=policy(z,stochastic_output=True)
                assert identical(out,policy.output_mean)
                parts.append(out.clone())
        finally:
            hook.remove()
        assert identical(torch.cat(parts),u)
    result=dict(**expect['diagnostic'],sha=digest(dest),gpu=CARDS)
    probe=dict(native=a,discarded=b['raw'],sigma=actor[STD].tolist(),action_std_before_cap=[0.]*8)
    return dict(**diag,models={key:result},n=len(x),inputs=src,probe={key:probe},train=train)


def job(root,host,key,seed,g):
    assert host=='original' and seed in BANKS and g==CARDS[SEEDS.index(seed)] and evaluation(key,seed)==key
    f=metadata(key)
    d=json.loads(f.read_bytes())
    for k,v in stamp(key).items():
        assert d[k]==v
    assert list(d['models'])==[key] and d['train'].get('dataset','plain')==ARMS[CELLS[key][0]]
    y=d['models'][key]
    path=endpoint(root,key)
    raw=load(path)
    assert y==dict(**raw['diagnostic'],sha=digest(path),gpu=CARDS)
    assert (y['key'],y['name'],y['source'],y['multiplier'])==(key,label(CELLS[key]),d['train']['sha'],MULT)
    assert raw['actor_state_dict'][STD].tolist()==d['probe'][key]['sigma']
    assert d['probe'][key]['action_std_before_cap']==[0.]*8 and y['mean_only'] is True
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(key+t)).exists() for t in ('.json','-summary.json'))
    return folder,path,y['sha'],digest(f),BANKS[seed]


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv)==4 and sys.argv[2] in CELLS.values() and sys.argv[3] in ('create','check')
        print(json.dumps(make(root,sys.argv[2],sys.argv[3]=='create'),indent=2,allow_nan=False))
