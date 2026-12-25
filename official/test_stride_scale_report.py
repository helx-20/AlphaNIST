"""Test difference-in-differences orientation, common draws, degeneracy and the existing 84k cell."""
from pathlib import Path
import json,sys
import numpy as np
from stride_scale_report import (AGES,ORDER,TYPES,PIN,HERE,ORIGINAL,PROOF,limits,infer,key,grid,digest,load,
                                 draw_by_task,stride_source,receipt,make,filename,SEEDS,verify,torch)


def test():
    values=np.array([88.,91.,89.,91.,91.,96.,86.,82.])
    out=np.array([[1,0,-1],[3,5,2],[-2,-9,-7]])
    np.testing.assert_array_equal(limits(values),out)
    np.testing.assert_array_equal(limits(np.tile(values,(9,1))),np.tile(out,(9,1,1)))
    rng=np.random.default_rng(567)
    slots=rng.integers(0,40,(5,5,74))
    x={k:rng.random(slots.shape)<p for k,p in zip(ORDER,values/100,strict=True)}
    x[key(88)]=x[key(84)]
    s=infer(x,slots,500)
    assert s['rows']['88']['scaled']['joint'] is None
    joint=[]
    for m in [False,True]:
        gaps=np.stack([x[key(a,m)].astype(int)-x[key(84,m)].astype(int) for a in AGES[1:]],-1)
        joint.append(draw_by_task(gaps,slots,500).mean(0))
    draws=np.stack([*joint,joint[1]-joint[0]],-1)
    raw=np.stack([x[k] for k in ORDER],-1).mean((0,1,2))*100
    estimate=limits(raw)
    sd=draws.std(0,ddof=1)
    keep=sd>1.e-11
    q=np.quantile((np.abs(draws[:,keep]-estimate[keep])/sd[keep]).max(1),.95)
    assert abs(s['critical']-q)<1.e-10
    for i,a in enumerate(AGES[1:]):
        for j,t in enumerate(TYPES):
            r=s['rows'][str(a)][t]
            assert abs(r['pp']-estimate[i,j])<1.e-10
            if keep[i,j]:
                np.testing.assert_allclose(r['joint'],estimate[i,j]+np.array([-1.,1.])*q*sd[i,j])
                np.testing.assert_allclose(r['single'],np.quantile(draws[:,i,j],[.025,.975]),atol=1.e-10)
    flat=infer({k:x[ORDER[0]] for k in ORDER},slots,100)
    assert flat['critical'] is None and all(r['joint'] is None for a in flat['rows'].values() for r in a.values())
    print('matched pairs, native signs, nine simultaneous intervals and degenerate case passed')


def prior(root):
    assert digest(HERE/'stride_scale.py')==PIN and digest(grid.FILE)==PROOF
    src=Path('noiseGrid78full.json')
    assert digest(src)==ORIGINAL
    sweep=json.loads(src.read_bytes())
    metadata=json.loads(grid.FILE.read_bytes())
    p,r=stride_source.source(root,key(84,False))
    assert r['sha']==grid.PINS['o']
    dest=grid.checkpoint(root,key(84))
    grid.validate(load(dest),grid.build(key(84),load(p)['actor_state_dict']))
    for seed in SEEDS:
        receipt(key(84),3,seed)
    first=sweep['totals'][key(84,False)]['success']
    for a,g in zip((88,92),(4,-33),strict=True):
        report=json.loads(Path(f'stride{a+1}ppo{a}.json').read_bytes())
        assert verify(report)==verify(sweep)
        assert report['totals'][key(a,False)]['success']==first+g
        d=json.loads(filename(a).read_bytes())
        assert make(root,a,False)==d and d['inputs']==metadata['inputs']
    from stride_scale_note import check_delta,report
    from copy import deepcopy
    totals={}
    paired={}
    scales={}
    for a in AGES:
        for m in (False,True):
            totals[key(a,m)]=sweep['totals'][key(84,m)]
        scales[str(a)]=dict(native=metadata['probe'][key(84,False)]['std'],
                            scaled=metadata['probe'][key(84)]['action_std_before_cap'])
        paired[str(a)]=dict(gain={name:dict(increases=0,decreases=0,net=0) for name in ('clean','safety','timeout')})
    means=torch.tensor(scales['84']['native'])
    assert (means*.6).tolist()==scales['84']['scaled']
    s=infer({k:np.zeros((5,5,20),bool) for k in ORDER},np.zeros((5,5,20),int),100)
    t=report(dict(stats=s,paired=paired,scales=scales,totals=totals))
    assert '未分出' in t and '未判定' in t and '96,000' in t
    blank={col:dict(net=0,increases=0,decreases=0,by_bank=[0]*5,by_task=[0]*5)
           for col in ('clean','safety','timeout')}
    check_delta(blank,totals[key(84)],totals[key(84)])
    bad=deepcopy(blank)
    bad['clean']['by_task']=[0,0,0,1,-1]
    try:
        check_delta(bad,totals[key(84)],totals[key(84)])
    except AssertionError:
        pass
    else:
        raise RuntimeError('different task margins accepted')
    print('84k grid model and logs, two earlier native scores, two scaled checkpoints and notes matched')


if __name__=='__main__':
    torch.set_num_threads(2)
    test()
    if len(sys.argv)>1:
        prior(Path(sys.argv[1]))
