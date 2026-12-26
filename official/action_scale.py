"""Exploratory attenuation estimated on disjoint paired batches. No model selection here."""
import json
import sys
from pathlib import Path
from hashlib import sha256
import numpy as np
from action_stats import boot,interval

RUNS=('AB','AC')
SEED=8552


def fit(t):
    assert t.shape==(2,4) and (t[:,2]>0.).all()
    return np.clip(t[:,1]/t[:,2],0.,1.)


def risk(t,c):
    n,xy,xx,yy=np.moveaxis(t,-1,0)
    assert (n>0.).all()
    return (yy+c*c*xx-2.*c*xy)/n


def effect(t,c):
    v=risk(t,c)
    return np.stack((v-risk(t,1.),v-risk(t,0.)),axis=-1).reshape(*t.shape[:-2],4)


def analyze(d):
    assert d.shape==(96,2,4,3,11)
    both=d[:,:,:,0,:4].sum(2)
    x,y=both[:48],both[48:]
    coef=fit(x.sum(0))
    t=y.sum(0)
    observed=effect(t,coef)
    rng=np.random.default_rng(SEED)
    draws=rng.multinomial(48,np.ones(48)/48,10000)
    reps=effect((draws@y.reshape(48,-1)).reshape(10000,2,4),coef)
    keys=[p+'_'+k for p in RUNS for k in ('scaled_minus_raw','scaled_minus_zero')]
    summary=dict(seed=SEED,train=x.sum(0).tolist(),held=t.tolist(),coef=coef.tolist(),
                 mse=[risk(t,v).tolist() for v in (0.,1.,coef)],
                 **interval(keys,observed,reps))
    return summary


def main(root):
    src=(root/'bootSamples85.json').read_bytes()
    stats=json.loads((root/'bootStats85.json').read_bytes())
    data=json.loads(src)
    assert dict(source=sha256(src).hexdigest(),actor=data['actor'],table=data['table'],**boot(data))==stats
    assert data['fields'][:4]==['n','xy','xx','yy']
    assert [q['index'] for q in data['blocks']]==list(range(31000,31096))
    z=analyze(np.asarray([q['sums'] for q in data['blocks']]))
    return dict(source=stats['source'],actor=stats['actor'],table=stats['table'],**z)


if __name__=='__main__':
    print(json.dumps(main(Path(sys.argv[1])),indent=2,allow_nan=False))
