"""Make a single 60 percent standard-deviation checkpoint for a paired evaluation."""
from pathlib import Path
import json,sys
import torch
from actor_audit import inputs,network
from dose_source import BASE,BANKS,MULT,CARDS,SEEDS,STD,identical
from noise_grid import EVAL
from noise_cross import behavior,validate
from state_risk import digest,load
from opposed_panel import AGES,NEW,GATE,label,reference,evidence
import opposed_source as src

HERE=Path(__file__).resolve().parent
STAGES={"73":["o76m73"],"74":["o76m74"],"75":["o76m75"],"76":["o76m76"],"77":["o76m77"],"78":["o76m78"],"79":["o76m79"],"80":["o76m80"]}
ACTIVE={k:(NEW,int(a)) for a,keys in STAGES.items() for k in keys}
CELLS={k:label(*v) for k,v in ACTIVE.items()}
assert len(CELLS)==len(set(CELLS.values()))==8
assert set(ACTIVE.values())=={(NEW,a) for a in AGES}


def metadata(stage):
    assert stage in STAGES
    return Path(f'opposedScale{stage}.json')


def point(a):
    row=evidence(a)
    k=label(NEW,a)
    v=row['training'][k]
    assert v['sha']==row['totals'][k]['sha']
    assert v['gate']==GATE==digest(src.REPO/src.GATE) and v['age']==a*1000
    assert v['entropy_on']==((a-73)%4+1)*1000 and v['entropy_off']==0
    assert all(src.device(k,s)==g for s,g in zip(SEEDS,CARDS,strict=True))
    return row


def anchors(stage):
    return {reference(a).name:digest(reference(a)) for a in sorted({ACTIVE[k][1] for k in STAGES[stage]})}


def value(root,key):
    m,a=ACTIVE[key]
    name=CELLS[key]
    orig,row=src.source(root,name)
    assert orig.name==f'model_{a}000.pt' and digest(orig)==row['sha']
    assert json.loads(json.dumps(row,allow_nan=False))==point(a)['training'][name]
    return orig,row


def spec(key,actor,h):
    clone={k:t.clone() for k,t in actor.items()}
    assert clone[STD].shape==(8,) and (clone[STD]>0).all() and clone[STD].isfinite().all()
    clone[STD].mul_(MULT)
    return dict(diagnostic=dict(key=key,name=CELLS[key],source=h,multiplier=MULT),actor_state_dict=clone)


def endpoint(root,key):
    assert key in CELLS
    p=root/'opposedScale'/key/f'model_{int(key[-2:])}000.pt'
    assert p.resolve()==root.resolve()/'opposedScale'/key/p.name
    return p


def make(root,stage,save):
    assert digest(HERE/'evaluate.py')==EVAL
    torch.manual_seed(75156)
    obs,sets,src=inputs(root,BASE)
    obs=obs[sets['uniform']]
    assert len(obs)==9600
    net=network(obs)
    jobs={}
    probe={}
    with torch.inference_mode():
        for key in STAGES[stage]:
            orig,d=value(root,key)
            s=load(orig)['actor_state_dict']
            native,mu=behavior(net,obs,s)
            expected=spec(key,s,d['sha'])
            p=endpoint(root,key)
            if save and not p.exists():
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as f:
                    torch.save(expected,f)
            v=load(p)
            validate(v,expected)
            y=v['actor_state_dict']
            changed,replay=behavior(net,obs,y)
            assert identical(mu,replay) and identical(s[STD]*MULT,y[STD])
            assert native['mean']==changed['mean']
            jobs[key]=dict(**expected['diagnostic'],sha=digest(p),gpu=CARDS)
            probe[key]=dict(native=native,changed=changed,sigma=s[STD].tolist(),scaled=y[STD].tolist())
    assert len({j[k] for j in jobs.values() for k in ('sha','source')})==len(jobs)*2
    return dict(stage=stage,original=anchors(stage),gate=GATE,program=digest(HERE/'opposed_scale.py'),base=EVAL,models=jobs,
                n=len(obs),inputs=src,seeds=list(SEEDS),probe=probe)


def job(root,host,key,seed,g):
    assert host=='original' and seed in BANKS and g==CARDS[SEEDS.index(seed)]
    stage,=[n for n,v in STAGES.items() if key in v]
    meta=metadata(stage)
    d=json.loads(meta.read_bytes())
    assert d['program']==digest(HERE/'opposed_scale.py') and d['base']==EVAL==digest(HERE/'evaluate.py')
    assert d['stage']==stage and d['seeds']==list(SEEDS) and set(d['models'])==set(STAGES[stage])
    assert d['original']==anchors(stage) and d['gate']==GATE
    assert d['models'][key]['source']==point(ACTIVE[key][1])['training'][CELLS[key]]['sha']
    y=d['models'][key]
    path=endpoint(root,key)
    h=digest(path)
    raw=load(path)
    assert y==dict(**raw['diagnostic'],sha=h,gpu=CARDS)
    assert (y['multiplier'],y['key'],y['name'])==(MULT,key,CELLS[key])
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
        print(json.dumps(make(root,sys.argv[2],sys.argv[3]=='create'),indent=2,allow_nan=False))
