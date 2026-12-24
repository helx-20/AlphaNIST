"""Fix each arm's execution noise to the eight official 69k scales at later open checkpoints."""
import json,sys
from pathlib import Path
import torch
from actor_audit import network,inputs
from five_banks import BANKS,BASE
from fixed_five import SEEDS,verify
from matched_swap import PROOF,FILE,originals
from noise_cross import behavior,validate
from policy_probe import STD,identical
from state_risk import digest,load
from tail_swap import swap
from open_trend import identity

ARMS={'o':'official','p':'plain'}
AGES=(72,76)
GPU={'official':[0,1,0,1,0],'plain':[0,0,1,0,1]}


def later(root,m,a):
    f,k,start=identity(m,a)
    path=Path(f+'.json')
    d=json.loads(path.read_bytes())
    assert m in GPU and a in AGES and d['machine']=='original' and d['at']==a*1000
    if m=='official':
        from stride_source import source
    elif a==72:
        from reach_source import source
    else:
        from steady_source import source
    model,t=source(root,k)
    assert t==d['training'][k] and t['sha']==d['totals'][k]['sha']==digest(model)
    assert (t['age'],t['entropy_on'],t['entropy_off'])==(a*1000,(a-start)*1000,0)
    g=[r['logs'][k]['gpu'] for r in d['records']]
    assert [r['seed'] for r in d['records']]==list(SEEDS) and g==GPU[m]
    return d,load(model)['actor_state_dict'],dict(key=k,sha=t['sha'],summary=digest(path),gpu=g)


def name(code,age):
    assert code in ARMS and age in AGES
    return f'c77{code}{age}'


def checkpoint(root,k,a):
    return root/'fixedStd77'/k/f'model_{a}000.pt'


def make(root,a,save):
    assert a in AGES
    _,ref,states,prev=originals(root)
    anchor=states['official']
    checks={}
    jobs={}
    torch.manual_seed(75156)
    obs,sets,src=inputs(root,BASE)
    obs=obs[sets['uniform']]
    assert len(obs)==9600
    net=network(obs)
    with torch.inference_mode():
        checks['reference'],_=behavior(net,obs,anchor)
        for code,m in ARMS.items():
            k=name(code,a)
            d,actor,meta=later(root,m,a)
            assert verify(d)==verify(prev[m]) and meta['gpu']==ref[m]['gpu']
            spec=dict(key=k,mean=m,scale='official69',age=a,source_mean=meta['sha'],
                      source_scale=ref['official']['sha'],proof=PROOF)
            expected=dict(diagnostic=spec,actor_state_dict=swap(actor,anchor))
            path=checkpoint(root,k,a)
            assert path.resolve()==root.resolve()/'fixedStd77'/k/path.name
            if save and not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as out:
                    torch.save(expected,out)
            data=load(path)
            validate(data,expected)
            y=data['actor_state_dict']
            checks[m],first=behavior(net,obs,actor)
            checks[k],second=behavior(net,obs,y)
            assert identical(first,second) and checks[m]['mean']==checks[k]['mean']
            assert identical(y[STD],anchor[STD]) and checks[k]['std']==checks['reference']['std']
            assert checks[m]['raw']!=checks[k]['raw'] and not identical(actor[STD],y[STD])
            jobs[k]=dict(**spec,sha=digest(path),base=meta,gpu=GPU[m],std=actor[STD].tolist())
    return dict(basis=PROOF,age=a,models=jobs,reference=ref['official'],probe=checks,
                inputs=src,n=len(obs))


def job(root,host,k,seed,gpu):
    assert host=='original' and k in {name(c,a) for c in ARMS for a in AGES}
    c=k[3]
    a=int(k[-2:])
    snap=Path(f'commonJobs{a}.json')
    r=json.loads(snap.read_bytes())
    assert r['basis']==digest(FILE)==PROOF and r['age']==a and seed in BANKS
    d=r['models'][k]
    assert d['key']==k and d['mean']==ARMS[c] and d['age']==a and d['proof']==PROOF
    assert d['source_mean']==d['base']['sha'] and d['source_scale']==r['reference']['sha']
    assert d['gpu']==d['base']['gpu']==GPU[d['mean']] and gpu==d['gpu'][SEEDS.index(seed)]
    table=root/'fiveBanks'/str(seed)
    path=checkpoint(root,k,a)
    assert digest(path)==d['sha'] and digest(table/'bank.pt')==BANKS[seed]
    assert not any((table/(k+t)).exists() for t in ('.json','-summary.json'))
    return table,path,d['sha'],digest(snap),BANKS[seed]


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv)==4 and sys.argv[2] in ('create','check')
        print(json.dumps(make(root,int(sys.argv[3]),sys.argv[2]=='create'),indent=2,allow_nan=False))
