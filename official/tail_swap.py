"""A matched 2 x 2 terminal diagnostic. The native pair is always the primary comparison."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from development_pairs import estimate
from five_banks import BANKS
from five_development import five_log,audit,summary
from fixed_five import STAMP,SEEDS,TASKS,verify
from long_panel import indicators
from long_suite import TAIL,lookup,run as suite
from policy_probe import STD,identical
from search_scoring import batch
from slowdown import outcomes,transition
from state_risk import digest,load


CROSS={'zmeanbstd':('endzero','endbonus'),'bmeanzstd':('endbonus','endzero')}
NATIVE={k:(k,k) for k in TAIL}
PAIR={**NATIVE,**CROSS}


def swap(mean,scale):
    assert set(mean)==set(scale) and STD in scale
    for model in (mean,scale):
        assert (model[STD]>0).all() and model[STD].shape==(8,)
        assert all(torch.isfinite(x).all() for x in model.values())
    assert all(x.shape==scale[k].shape and x.dtype==scale[k].dtype for k,x in mean.items())
    out={k:v.clone() for k,v in mean.items()}
    out[STD]=scale[STD].clone()
    assert all(identical(v,mean[k]) for k,v in out.items() if k!=STD)
    assert identical(out[STD],scale[STD])
    return out


def resolve(root,key,save=False):
    assert key in CROSS
    pair=Path('tailPair1000.json')
    record=json.loads(pair.read_bytes())
    native={name:lookup('original',name) for name in TAIL}
    assert record['final_models']==[v[1] for v in native.values()]
    assert record['matched_first_slots']==8192 and record['n']==1000
    a,b=CROSS[key]
    x,y=[load(native[name][0])['actor_state_dict'] for name in (a,b)]
    frozen=swap(x,y)
    spec=dict(mean=a,scale=b,sha_mean=native[a][1],sha_scale=native[b][1],source=digest(pair))
    folder=root/'tailNoise60'/key
    p=folder/'model_59000.pt'
    if save:
        folder.mkdir(parents=True,exist_ok=False)
        with p.open('xb') as f:
            torch.save(dict(diagnostic=spec,actor_state_dict=frozen),f)
    observed=load(p)
    assert set(observed)=={'diagnostic','actor_state_dict'} and observed['diagnostic']==spec
    assert set(observed['actor_state_dict'])==set(frozen)
    assert all(identical(v,observed['actor_state_dict'][k]) for k,v in frozen.items())
    return p,digest(p),digest(pair)


def job(root,machine,key,seed):
    assert machine=='original' and seed in BANKS and key in CROSS
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(key+suffix)).exists() for suffix in ('.json','-summary.json'))
    return folder,*resolve(root,key),BANKS[seed]


def compare(panel,indices,reps=5000):
    """Use one slot resample across all four cells, including the difference of differences."""
    assert set(panel)==set(PAIR)
    data={}
    fields=('clean','by100','safety','timeout')
    totals={}
    for name,(label,length) in panel.items():
        v=indicators(label,length)
        assert label.shape==indices.shape
        totals[name]={k:int(v[k].sum()) for k in fields}
        data.update({name+'_'+k:v[k] for k in fields})
    contrasts={
        'native':dict(endzero=1,endbonus=-1),
        'actor_at_off_std':dict(endzero=1,bmeanzstd=-1),
        'actor_at_on_std':dict(zmeanbstd=1,endbonus=-1),
        'std_at_off_actor':dict(endzero=1,zmeanbstd=-1),
        'std_at_on_actor':dict(bmeanzstd=1,endbonus=-1),
        'interaction':dict(endzero=1,bmeanzstd=-1,zmeanbstd=-1,endbonus=1)}
    formula={key+'_'+k:{name+'_'+k:a for name,a in group.items()}
             for key,group in contrasts.items() for k in fields}
    result=estimate(data,indices,formula,reps=reps)
    comparisons={}
    for key,group in contrasts.items():
        out={k:result[key+'_'+k] for k in fields}
        assert sum(out[k]['net'] for k in ('clean','safety','timeout'))==0
        if len(group)==2:
            b,a=list(group)
            assert group[b]==1 and group[a]==-1
            out['transition']=transition(panel[a][0],panel[b][0])
        comparisons[key]=out
    for k in fields:
        d={key:v[k]['net'] for key,v in comparisons.items()}
        assert d['native']==d['actor_at_off_std']+d['std_at_on_actor']
        assert d['native']==d['actor_at_on_std']+d['std_at_off_actor']
        assert d['interaction']==d['actor_at_off_std']-d['actor_at_on_std']
        assert d['interaction']==d['std_at_off_actor']-d['std_at_on_actor']
    return totals,comparisons


def run(root):
    path=Path('tailSuite60.json')
    primary=json.loads(path.read_bytes())
    assert primary==suite(root,'tail')
    ref=verify(primary)
    prior=json.loads(Path('tailPaired60.json').read_bytes())
    assert prior['evaluation']==digest(path) and prior['training']==digest(Path('tailPair1000.json'))
    trained={name:lookup('original',name) for name in TAIL}
    trained.update({name:resolve(root,name) for name in CROSS})
    assert len(set(v[1] for v in trained.values()))==4
    entries=[]
    values={k:[] for k in PAIR}
    indices=[]
    std={}
    for key,(model,_,_) in trained.items():
        std[key]=load(model)['actor_state_dict'][STD].tolist()
        assert len(std[key])==8
    for key,(_,other) in CROSS.items():
        assert std[key]==std[other]
    for j,seed in enumerate(SEEDS):
        folder=root/'fiveBanks'/str(seed)
        entry,clean,ix=audit(folder,seed,{m:(m,v[0]) for m,v in trained.items()})
        assert {k:entry[k] for k in ref[j]}==ref[j]
        indices.append(ix)
        logs={}
        for name,(model,sha,stamp) in trained.items():
            item=entry['models'][name]
            logs[name]=five_log('original',name,seed,item,model,stamp,folder)
            assert sha==item['sha']
            if name in TAIL:
                assert primary['records'][j]['models'][name]==item
                assert primary['records'][j]['logs'][name]==logs[name]
            rows=json.loads((folder/(name+'.json')).read_bytes())['trials']
            t=np.array([r['length'] for r in rows])
            label,_=outcomes(np.array([r['outcome'] for r in rows]),t)
            y,t=batch(label),batch(t)
            assert np.array_equal(y==0,clean[name])
            values[name].append(np.stack((y,t)))
        entries.append(dict(**entry,logs=logs))
    out=dict(manifest=STAMP,trials=102400,slots=37530,order=list(PAIR),tasks=list(TASKS),
             models=PAIR,records=entries,totals=summary(entries,list(PAIR)),std=std,
             primary=digest(path),native_pair=digest(Path('tailPaired60.json')))
    verify(out)
    table,effects=compare({k:np.stack(v,axis=1) for k,v in values.items()},np.stack(indices))
    native=prior['pairs']['endzero_minus_endbonus']
    assert effects['native']['transition']==native['transition']
    for key,x in native['outcomes'].items():
        y=effects['native'][key]
        assert all(x[k]==y[k] for k in ('net','by_task','by_bank','macro',*TASKS,'won','lost'))
    return dict(**out,counts=table,comparisons=effects)


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==5:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4])))
    elif sys.argv[2]=='analyze':
        print(json.dumps(run(root),indent=2,allow_nan=False))
    else:
        assert sys.argv[2] in ('create','check')
        for name in CROSS:
            print(name,resolve(root,name,sys.argv[2]=='create')[1])
