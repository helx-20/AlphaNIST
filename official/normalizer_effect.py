"""Separate policy weights, normalization buffers and action noise on fixed inputs."""
from itertools import permutations,product
import json
from pathlib import Path
import sys

import torch

from actor_audit import inference,inputs,network,shifts
from entropy_drift import exceed
from five_banks import BASE
from guard import limits
from joint_compare import verified
from long_suite import PLAIN,BONUS
from state_risk import digest,load

NAMES=('network','normalization','noise')
KEYS=tuple(''.join(d) for d in product('01',repeat=3))


def decompose(cube):
    """Average the marginal effect of each change across all six orders."""
    assert set(cube)==set(KEYS)
    v={k:torch.tensor(x,dtype=torch.float64) for k,x in cube.items()}
    assert all(x.shape==v['000'].shape and torch.isfinite(x).all() for x in v.values())
    d={k:[] for k in NAMES}
    for order in permutations(range(3)):
        a='000'
        for i in order:
            b=a[:i]+'1'+a[i+1:]
            d[NAMES[i]].append(v[b]-v[a])
            a=b
        assert a=='111'
    z={k:torch.stack(x).mean(0) for k,x in d.items()}
    torch.testing.assert_close(sum(z.values()),v['111']-v['000'],rtol=1.e-12,atol=1.e-14)
    return {k:x.tolist() for k,x in z.items()}


def combine(model,obs,mask,params,bound):
    """Swap all four input-statistics buffers together. Never train or save a mixed actor."""
    out={}
    scales=[p['distribution.std_param'].double() for p in params]
    for i,j in product(range(2),repeat=2):
        mu,sd=inference(model,obs,params[i],params[j])
        assert torch.equal(sd,scales[i])
        for k,s in enumerate(scales):
            out[f'{i}{j}{k}']=exceed(mu[mask],s,bound)['probability']
    assert all(len(x)==7 and all(0<=p<=1 for p in x) for x in out.values())
    return dict(cells=out,contributions=decompose(out),shifts=shifts(*params))


def actor(stem,step,sha):
    path=verified(Path(stem+'.log'),step,offset=1000 if stem in (PLAIN,BONUS) else 0)
    assert digest(path)==sha
    params=load(path)['actor_state_dict']
    assert {k for k in params if k.startswith('obs_normalizer.')}=={
        'obs_normalizer.'+k for k in ('count','_mean','_var','_std')}
    return params


def analyze(root,mode):
    torch.manual_seed(75156)
    obs,groups,sources=inputs(root,BASE)
    mask=groups['uniform']
    assert mask.sum()==9600
    net=network(obs)
    bound=limits('cpu',.9).double()
    records={}
    if mode=='history':
        path=Path('entropyHistory60.json')
        ref=json.loads(path.read_bytes())
        for name,seq in ref['arms'].items():
            a,b=seq[0],seq[-1]
            assert (a['at'],b['at'])==(54000,59000)
            stems={'off_restart':('SearchOrdinaryS66U1000',PLAIN),
                   'on_continuous':('LongControlStableA',)*2}[name]
            params=[actor(s,r['at'],r['model']) for s,r in zip(stems,[a,b],strict=True)]
            z=combine(net,obs,mask,params,bound)
            for cell,label in [('000','initial_actor_initial_std'),('001','initial_actor_current_std'),
                               ('110','current_actor_initial_std'),('111','current_actor_current_std')]:
                assert z['cells'][cell][6]==b[label]
            assert z['cells']['000'][6]==a['current_actor_current_std']
            records[name]=dict(models=[a['model'],b['model']],**z)
    else:
        assert mode=='pair'
        path=Path('entropyDrift60.json')
        ref=json.loads(path.read_bytes())
        assert ref['training']==digest(Path('entropyPair5000.json'))
        for t in range(55000,60000,1000):
            j=(t-54000)//200
            frames=[ref[k]['frames'][j] for k in ('off','on')]
            assert all(f['iteration']==t for f in frames)
            params=[actor(s,t,f['sha']) for s,f in zip([PLAIN,BONUS],frames,strict=True)]
            z=combine(net,obs,mask,params,bound)
            for i,f in enumerate(frames):
                assert z['cells'][str(i)*3]==f['actual']['probability']
            point=ref['j7'][j-1]
            assert point['iteration']==t
            assert z['cells']['001'][6]==point['off_on'] and z['cells']['110'][6]==point['on_off']
            records[str(t)]=dict(models=[f['sha'] for f in frames],**z)
    assert sources==ref['sources']
    return dict(mode=mode,observations=int(mask.sum()),sources=sources,reference=digest(path),
                axes=NAMES,bound=bound.tolist(),records=records)


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('history','pair')
    torch.set_num_threads(4)
    print(json.dumps(analyze(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))
