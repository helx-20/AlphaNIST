"""Compare expected clipping at fixed inputs with observed clipping along the policy's own trajectories."""
import json
from pathlib import Path
import sys
import torch

from actor_audit import inputs,network,inference
from entropy_drift import exceed
from five_banks import BASE,locate
from fixed_five import TASKS,SEEDS,STAMP,verify
from guard import limits
from joint_compare import verified
from normalizer_effect import combine
from state_risk import digest,load


def observed(records,name,sha):
    assert [r['seed'] for r in records]==list(SEEDS)
    steps=[]
    clipped=[]
    for r in records:
        m=r['models'][name]
        assert m['sha']==sha
        n,x=m['actions'],m['over_cap']
        assert 20480<=n<=375*20480 and 0<=x<=n
        assert type(n) is type(x) is int and x/n==m['common_limit_rate']
        steps.append(n)
        clipped.append(x)
    return dict(actions=sum(steps),over=sum(clipped),rate=sum(clipped)/sum(steps),
                steps_by_bank=steps,count_by_bank=clipped,records=[r['models'][name]['record'] for r in records])


def fixed(root):
    torch.manual_seed(75156)
    obs,groups,sources=inputs(root,BASE)
    assert groups['uniform'].sum()==9600
    mask=groups['uniform']
    net=network(obs)
    bound=limits('cpu',.9).double()
    out={}
    for key,earlier,stem,report in [('plain','ordinary','ExtendOrdinaryS68U5000','jointDrift56.json'),
                                    ('adaptive','official','AdaptiveS68U5000','adaptiveDrift58.json')]:
        path=Path(report)
        drift=json.loads(path.read_bytes())
        assert drift['sources']==sources and drift['wrist_bound']==float(bound[6])
        focus=drift['models'][key]['uniform']
        log=Path(stem+'.log')
        summary=Path(stem+'.json')
        data=json.loads(summary.read_bytes())
        first,sha,_=locate('original',earlier)
        assert data['parent' if key=='adaptive' else 'start']==sha
        assert data['log']==digest(log)
        last=verified(log,59000,offset=1000)
        files=first,last
        models=[digest(m) for m in files]
        assert models==[sha,data['trace'][-1]['sha']]
        actors=[load(m)['actor_state_dict'] for m in files]
        effect=combine(net,obs,mask,actors,bound)
        readings={}
        for j,(a,field) in enumerate(zip(actors,('first','last'),strict=True)):
            mu,sd=inference(net,obs,a)
            x=exceed(mu[mask],sd,bound)
            assert x['probability']==effect['cells'][str(j)*3]
            assert x['positive'][6]==focus['all_steps']['wrist'][field]['positive']
            assert x['negative'][6]==focus['all_steps']['wrist'][field]['negative']
            assert sd.tolist()==(focus['initial_std'] if not j else focus['all_steps']['std'])
            readings[field]=dict(model=models[j],**x)
        if key=='plain':
            historical=json.loads(Path('normalizerHistory56.json').read_bytes())
            assert sources==historical['sources']
            prior=historical['records']['off_restart']
            assert prior['models']==models and prior['cells']==effect['cells']
        out[key]=dict(drift=digest(path),training=digest(summary),models=models,readings=readings,
                      cells=effect['cells'],contributions=effect['contributions'])
    return dict(sources=sources,n=int(mask.sum()),limits=bound.tolist(),arms=out)


def run(root):
    result=fixed(root)
    a,b=Path('officialFive.json'),Path('adaptiveFive59000.json')
    early=json.loads(a.read_bytes())
    late=json.loads(b.read_bytes())
    assert verify(early)==verify(late)
    end=Path('officialEndpoint58.json')
    d=json.loads(end.read_bytes())
    assert d['manifest']==STAMP and d['initial']['control']==digest(a) and d['endpoint']==digest(b)
    for key,alias in [('plain','ordinary'),('adaptive','official')]:
        v=result['arms'][key]
        for period,r,name in [('first',early,alias),('last',late,key+'59')]:
            m=v['readings'][period]
            assert r['totals'][name]['success']==d['counts'][key+('54' if period=='first' else '59')]['clean']
            m['observed']=observed(r['records'],name,m['model'])
    return dict(manifest=STAMP,tasks=list(TASKS),banks=list(SEEDS),endpoint=digest(end),**result)


if __name__=='__main__':
    assert len(sys.argv)==2
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
