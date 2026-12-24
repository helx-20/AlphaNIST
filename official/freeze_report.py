"""Verify all paired starts and measurements. Keep the actual vectors on the training host."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch
from freeze_stats import joint,signal


ARMS=('control','current','binary','weighted')
POLICY='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'
NETS='e4e53b0c898c6fc6976962874b2e6fa55c5ce35341efdf51b6cb832bb9d62472'
LAW='77f3550d887db248dedce4ec35a218d6d08a689a157bdc20d12f283483628531'
RISK='11bda3b76752cfe7e5bf8379561fbbb49d1d5df26537ecf8f35c8150def8042a'
CODE='a82c6a9273f8df05ddc1191cd13b4076e8a4f7e1e9da2f342bb6c8cad21adfdb'
D=1749136


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def unregularized(jobs):
    job=jobs/'SearchGrowplainS72U5000'
    f,=job.glob('logs/rsl_rl/nist/*/model_72000.pt')
    assert sha(f)==POLICY
    cfg=(f.parent/'params/agent.yaml').read_text()
    assert 'std_type: scalar' in cfg and 'std_range: !!python/tuple\n    - 1.0e-06\n    - 1000000.0' in cfg
    state=torch.load(f,map_location='cpu',weights_only=False)['actor_state_dict']
    offset=0
    entropy=np.zeros(D)
    seen=False
    for k,p in state.items():
        if k.startswith('obs_normalizer.'):
            continue
        if k=='distribution.std_param':
            assert p.shape==(8,) and p.min()>1.e-6 and p.max()<1.e6
            entropy[offset:offset+len(p)]=-.006/p.numpy().astype(np.float64)
            seen=True
        offset+=p.numel()
    assert offset==D and seen
    return entropy


def validate(r,arm,index,rank):
    assert r['arm']==arm and r['index']==index and r['rank']==rank
    assert r['actor']==POLICY and r['table']==LAW and r['risk']==RISK and r['nets']==NETS
    assert r['seed']==7700000+20*index+rank and r['warm']==352
    assert len(r['ages'])==351 and r['ages'][-1]==0 and min(r['ages'])>=0 and sum(r['ages'])==4096
    assert len(r['incoming'])==4 and min(r['incoming'])>=0 and sum(r['incoming'])==4096
    fault,n,ok,safety=r['totals']
    assert fault==0 and n>=ok+safety and min(ok,safety)>0 and r['replay_max']==0.
    assert 0<r['mass']<4096*32*2.8 and r['drawn']>4096
    if arm=='control':
        assert not r['active'] and r['copies']==r['forks']==0 and r['incoming'][2]==4096
    else:
        assert [a[0] for a in r['active']]==[0,8,16,24]
        assert all(0<t<=c<=3*t for _,t,c in r['active'])
        if arm=='current':
            assert r['copies']>r['forks']>0
        else:
            assert r['copies']==r['forks']>0 and all(t==c for _,t,c in r['active'])
    return tuple(r[k] for k in ('slots','first','rng','before','end'))


def gram(x):
    return x@x.T


def read(jobs,arm,base,pilot=False):
    phase='Pilot' if pilot else 'Run'
    job=jobs/('Fz'+arm.capitalize()+phase+'fz2')
    logs=jobs.parent/'NIST-official'
    assert (logs/(job.name+'.out')).read_text().endswith('DONE\n')
    assert sha(job/'freeze.sha')==CODE
    folder=job/'data/target20/search/SearchGrowplainS74U36'
    points=range(100,102) if pilot else range(64)
    assert len(list(folder.glob('block-*.json')))==2*len(points)
    assert len(list(folder.glob('gradient-*.pt')))==len(points)
    files=[]
    columns=['native'] if arm=='control' else ['native','retained']
    g={k:np.empty((len(points),D),dtype=np.float64) for k in columns}
    runs=[]
    for j,i in enumerate(points):
        for rank in (0,1):
            f=folder/f'block-{i}-{rank}.json'
            r=json.loads(f.read_bytes())
            sig=validate(r,arm,i,rank)
            assert base.setdefault((i,rank),sig)==sig,(arm,i,rank)
            files.append(sha(f))
            runs.append(r)
        f=folder/f'gradient-{i}.pt'
        files.append(sha(f))
        vectors=torch.load(f,map_location='cpu',weights_only=True)
        assert list(vectors)==columns
        for k,x in vectors.items():
            assert x.shape==(D,) and x.dtype==torch.float32 and torch.isfinite(x).all()
            g[k][j]=x.numpy()
    sums=lambda k:np.array([r[k] for r in runs]).sum(axis=0).tolist()
    ages=sums('ages')
    avg=sum(i*x for i,x in enumerate(ages))/sum(ages)
    assert len({sig[0] for sig in base.values()})==len(base)
    assert len({sig[2] for sig in base.values()})==len(base)
    return g,dict(arm=arm,hashes=files,incoming=sums('incoming'),totals=sums('totals'),ages=ages,
                  mean_age=avg,over127=sum(ages[128:]),forks=sums('forks'),copies=sums('copies'),
                  splits_by_step=None if arm=='control' else np.array([np.array(r['active'])[:,1:] for r in runs]).sum(0).tolist(),
                  max_logp=max(r['replay_max'] for r in runs))


def run(jobs,pilot=False):
    seen={}
    meta={}
    x,meta['control']=read(jobs,'control',seen,pilot)
    x=x['native']
    ent=unregularized(jobs)
    regular=signal(x)
    policy=signal(x-ent)
    assert abs(regular['variance']-policy['variance'])<1.e-9*regular['variance']
    a=gram(x)
    arms={}
    for arm in ARMS[1:]:
        batch,meta[arm]=read(jobs,arm,seen,pilot)
        for label,y in batch.items():
            arms[arm+'_'+label]=(gram(y),gram(y-x))
        del batch,y
    block_id=hashlib.sha256(json.dumps(list(seen.values())).encode()).hexdigest()
    return dict(pilot=pilot,actor=POLICY,network=NETS,table=LAW,risk=RISK,code=CODE,paired=block_id,
                coordinates=D,warm=352,measured=32,lanes=8192,records=meta,with_entropy=regular,
                entropy_norm2=float(ent@ent),without_entropy=policy,comparison=joint(a,arms))


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('pilot','formal')
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]=='pilot'),indent=2,allow_nan=False))
