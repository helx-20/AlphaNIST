"""Actor-only diagnostic for a locked seven-way choice and matched uniform PPO.

No trained file is edited. The execution cap is independent of the diagonal policy scale.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from actor_audit import inputs,network
from catalog_suite import source
from entropy_drift import exceed
from five_banks import BANKS,BASE,OFFICIAL,locate
from fixed_five import SEEDS,verify
from guard import execute,limits
from policy_probe import STD,identical
from replica_choice import check,freeze,CONTROL,ORDER
from state_risk import load,digest
from tail_swap import swap

# First entry supplies everything except distribution.std_param. Second supplies all eight scales.
CROSS={'sdw58s59':('w58','w59'),'sdw59s58':('w59','w58'),
       'sdu58s59':('u58','u59'),'sdu59s58':('u59','u58'),
       'sdoldsw':('old','w59'),'sdw59su':('w59','u59'),'sdu59sw':('u59','w59')}
NATIVE=('old','w58','w59','u58','u59')
LOCK='replicaChoice63.json'


def sources(root):
    choice=json.loads(Path(LOCK).read_bytes())
    name=check(choice)
    assert name in ORDER and choice['control']==CONTROL and choice['endpoint']==59000
    model,h,_=locate('original','official')
    assert h==digest(model)==OFFICIAL==choice['parent']
    paths={'old':model}
    ids={'old':h}
    devices={'old':[0,0,1,0,1]}
    prior=None
    files={}
    for age in (58,59):
        f=Path(f'catalog{age}.json')
        files[str(age)]=digest(f)
        r=json.loads(f.read_bytes())
        current=verify(r)
        assert r['at']==age*1000 and r['machine']=='original' and r['reference']==CONTROL
        assert r['parent']==h and r['closed_endpoint']==(age==59)
        if age==59:
            assert current==prior and freeze(r)==choice
        prior=current
        for k,m in [('w',name),('u',CONTROL)]:
            key=k+str(age)
            native=m+str(age)
            p,tr=source(root,native)
            assert tr==r['training'][native] and tr['sha']==r['totals'][native]['sha']==digest(p)
            assert tr['parent']==h and (tr['entropy_on'],tr['entropy_off'])==(4000,(age-58)*1000)
            paths[key]=p
            ids[key]=tr['sha']
            gpu=[row['logs'][native]['gpu'] for row in r['records']]
            assert gpu[0] in (0,1) and gpu[1:]==[0,1,0,1]
            devices[key]=gpu
    assert set(ids)==set(NATIVE) and len(set(ids.values()))==5
    assert devices['w58']==devices['w59'] and devices['u58']==devices['u59']
    return paths,dict(choice=digest(Path(LOCK)),selected=name,source=files,sha=ids,device=devices)


def build(key,states,meta):
    mean,scale=CROSS[key]
    actor=swap(states[mean],states[scale])
    assert not identical(states[mean][STD],actor[STD])
    spec=dict(key=key,mean=mean,scale=scale,source_mean=meta['sha'][mean],
              source_scale=meta['sha'][scale],choice=meta['choice'])
    return dict(diagnostic=spec,actor_state_dict=actor)


def validate(data,expected):
    assert set(data)=={'diagnostic','actor_state_dict'} and data['diagnostic']==expected['diagnostic']
    actor=data['actor_state_dict']
    assert set(actor)==set(expected['actor_state_dict'])
    for k,v in expected['actor_state_dict'].items():
        assert identical(actor[k],v),k


def checkpoint(root,key,states,meta,save=False):
    assert key in CROSS
    expected=build(key,states,meta)
    age=54 if CROSS[key][0]=='old' else int(CROSS[key][0][1:])
    dest=root/'noiseCross63'/key/f'model_{age}000.pt'
    assert dest.resolve()==root.resolve()/'noiseCross63'/key/dest.name
    if save and not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as f:
            torch.save(expected,f)
    data=load(dest)
    validate(data,expected)
    return dest,digest(dest),data


@torch.inference_mode()
def behavior(net,obs,params):
    net.load_state_dict(params,strict=True)
    assert not net.training
    means=[]
    actions=[]
    # All cells get the same sequence of stochastic draws on this CPU-only input check.
    torch.manual_seed(639600)
    for batch in obs.split(512):
        raw=net(batch,stochastic_output=True)
        assert raw.shape==(len(batch),8) and torch.isfinite(raw).all()
        assert identical(net.output_std,params[STD].expand_as(raw))
        means.append(net.output_mean.clone())
        actions.append(raw)
    mu=torch.cat(means)
    raw=torch.cat(actions)
    assert mu.shape==raw.shape and torch.isfinite(mu).all()
    bound=limits('cpu',.9)
    clipped=execute(raw,bound)
    assert identical(clipped[:,7],raw[:,7])
    assert identical(clipped[:,:7],raw[:,:7].clamp(-bound,bound))
    risk=exceed(mu.double(),params[STD].double(),bound.double())
    sign=lambda t:sha256(t.contiguous().numpy().astype('<f4').tobytes()).hexdigest()
    return dict(mean=sign(mu),std=params[STD].tolist(),raw=sign(raw),executed=sign(clipped),
                any_arm=risk['any_arm'],by_joint=risk['probability'],
                clipped=int((raw[:,:7]!=clipped[:,:7]).any(1).sum())),mu


def fixed(root,states):
    torch.manual_seed(75156)
    obs,sets,src=inputs(root,BASE)
    obs=obs[sets['uniform']]
    assert len(obs)==9600
    net=network(obs)
    stats={}
    means={}
    with torch.inference_mode():
        for k in (*NATIVE,*CROSS):
            stats[k],means[k]=behavior(net,obs,states[k])
        for k,(a,b) in CROSS.items():
            assert identical(means[k],means[a]) and stats[k]['mean']==stats[a]['mean']
            assert stats[k]['std']==stats[b]['std'] and stats[k]['raw']!=stats[a]['raw']
    return dict(inputs=src,n=len(obs),limit=limits('cpu',.9).tolist(),cells=stats)


def prepare(root,save=False):
    paths,meta=sources(root)
    states={k:load(p)['actor_state_dict'] for k,p in paths.items()}
    items={}
    for k,(a,b) in CROSS.items():
        dest,h,data=checkpoint(root,k,states,meta,save)
        assert h not in meta['sha'].values()
        items[k]=dict(**data['diagnostic'],sha=h,gpu=meta['device'][a])
        states[k]=data['actor_state_dict']
    assert len({x['sha'] for x in items.values()})==len(CROSS)
    return dict(**meta,models=items,probe=fixed(root,states))


def job(root,host,key,seed,gpu):
    assert host=='original' and key in CROSS and seed in BANKS and gpu in (0,1)
    paths,meta=sources(root)
    proof=Path('noiseModels63.json')
    record=json.loads(proof.read_bytes())
    assert all(record[k]==v for k,v in meta.items())
    expected=record['models'][key]
    assert gpu==expected['gpu'][SEEDS.index(seed)]==meta['device'][CROSS[key][0]][SEEDS.index(seed)]
    states={k:load(paths[k])['actor_state_dict'] for k in CROSS[key]}
    dest,sha,data=checkpoint(root,key,states,meta)
    assert dict(**data['diagnostic'],sha=sha,gpu=meta['device'][CROSS[key][0]])==expected
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(key+s)).exists() for s in ('.json','-summary.json'))
    return folder,dest,sha,digest(proof),BANKS[seed]


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
        print(json.dumps(prepare(root,sys.argv[2]=='create'),indent=2,allow_nan=False))
