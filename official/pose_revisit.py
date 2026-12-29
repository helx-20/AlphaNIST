"""Timing overlap of the historical record with the same initial lanes in the annotated run."""
from pathlib import Path
import json,sys
import numpy as np
from pose_again import labels
from pose_replay import KEY,digest,SEEDS
from pose_impact import crossing


def run(root):
    proof=Path('poseCheck104.json')
    audit=json.loads(proof.read_bytes())
    p=Path('poseFeatures104.json')
    features=json.loads(p.read_bytes())
    assert features['source']==digest(proof)
    cases=[]
    times=[]
    for seed,x in zip(SEEDS,audit['records'],strict=True):
        prior=root/'fiveBanks'/str(seed)/(KEY+'.json')
        later=root/'pose104'/str(seed)/'pose104a.json'
        assert digest(prior)==x['original'] and digest(later)==x['record']
        for a,b in zip(json.loads(prior.read_bytes())['trials'],json.loads(later.read_bytes())['trials'],strict=True):
            assert all(a[k]==b[k] for k in ('model','sha','initial','lane','task','slots','seed','start_xy_z_tilt'))
            s,t=(np.array(r['length']) for r in (a,b))
            u,v=(np.array(r['outcome'],bool) for r in (a,b))
            equal=(u==v).all(1)&(s==t)
            times.append(int(np.minimum(s,t)[~equal].min(initial=376)))
            cases.append(np.stack([s,t,labels(u),labels(v),equal],1))
    s,t,x,y,e=np.concatenate(cases).T
    same=e.astype(bool)
    assert np.array_equal(np.bincount(x*4+y,minlength=16).reshape(4,4),features['transition']['matrix'])
    def stage(k):
        return np.searchsorted([1,8,32],k)
    h=[]
    for i in range(4):
        m=(x==1)&(stage(s)==i)
        q=[int(np.sum(m&cond)) for cond in (same,(y==1)&~same,y>1,y==0)]
        assert sum(q)==m.sum()
        h.append(dict(prior=int(m.sum()),again=int(np.sum((y==1)&(stage(t)==i))),movement=q))
    assert np.sum([r['movement'] for r in h],axis=0).tolist()==features['transition']['original_force']
    assert sum(v['again'] for v in h)==features['force']['total']['n']
    return dict(ref=digest(p),stages=h,first_terminal_change=times)


if __name__=='__main__':
    for c in (0.,1.,5.,10.,25.):
        assert crossing(np.array([c,c,c+.125]),c)==2 and crossing(np.array([c]),c) is None
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
