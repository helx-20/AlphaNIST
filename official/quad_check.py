"""Independent checks of four-worker KL adaptation and gradient means on the GP72 launch."""
from ast import literal_eval
import json
from pathlib import Path
import numpy as np


def policy_rate(previous,kl):
    # Comparisons in training are between a float32 scalar tensor and Python floats.
    k=np.float32(kl)
    assert float(k)==kl and np.isfinite(k)
    if k>np.float32(.02):
        previous=max(.00001,previous/1.5)
    elif np.float32(0)<k<np.float32(.005):
        previous=min(.01,previous*1.5)
    return float(np.float32(previous))


def inspect(lines,seen,initial,rates):
    assert len(rates)==4 and all(v==rates[0] for v in rates)
    checks=[s.split(' ',4) for s in lines if s.startswith('FOUR_REDUCTION ')]
    assert len(checks)==160
    seq=[[] for _ in range(4)]
    error=np.zeros((4,20,2,2,2))
    for _,rank,k,after,items in checks:
        rank,k,after=map(int,(rank,k,after))
        assert 0<=rank<4 and 1<=k<=20 and after in (0,1)
        seq[rank].append((k,after))
        stats=np.array(literal_eval(items),np.float64)
        assert stats.shape==(2,2) and np.isfinite(stats).all()
        assert (stats[:,0]>0).all() and (stats[:,1]>=0).all() and (stats[:,1]<2.e-5).all()
        error[rank,k-1,after]=stats
    assert seq==[[(i,j) for i in range(1,21) for j in (0,1)]]*4
    for i in range(1,4):
        np.testing.assert_allclose(error[i,:,:,:,0],error[0,:,:,:,0],rtol=1.e-12,atol=0)
    updates=[s.split(' ',3) for s in lines if s.startswith('FOUR_ADAPT ')]
    assert len(updates)==seen==len(rates[0])
    start=initial
    kl=[]
    triplets=[]
    for i,(_,step,count,values) in enumerate(updates,1):
        assert int(step)==i and int(count)==13369475072+i*524288
        trace=literal_eval(values)
        assert len(trace)==20
        for measured,actual in trace:
            previous=start
            start=policy_rate(start,measured)
            assert actual==start,(i,measured,actual,start)
            kl.append(measured)
            triplets.append((measured,previous,start))
        assert start==rates[0][i-1]
    v=np.asarray(kl,np.float32)
    a=np.array(triplets)
    return dict(ranks=4,updates=seen,observations=int(count),steps=seen*524288,
                max_relative=error[...,1].max((0,1)).tolist(),gradient_checks=len(checks),
                inner=len(kl),kl_quantiles=np.quantile(v,[0,.5,.9,.99,1]).tolist(),
                above=int((v>np.float32(.02)).sum()),low=int(((v>0)&(v<np.float32(.005))).sum()),
                raised=int((a[:,2]>a[:,1]).sum()),lowered=int((a[:,2]<a[:,1]).sum()),
                at_floor=int((a[:,2]==float(np.float32(1.e-5))).sum()))


def align(data):
    from state_risk import digest
    name='SearchGrowplainS74U'+str(data['updates'])
    path=Path(name+'.json')
    old=json.loads(path.read_bytes())
    assert old['stem']==name and old['log']==digest(path.with_suffix('.log'))
    for k in ('parent','ticks','start','initial_lr','age','bank','sim','entropy_on','entropy_off','arm'):
        assert old[k]==data[k],k
    assert old['entropy_on']==data['updates'] and not old['entropy_off']
    for k in ('table','ratio','risk','sha'):
        assert old['reference'][k]==data['reference'][k]
    assert [r['seed'] for r in data['ranks']]==[74,75,76,77]
    assert data['first'][:2]==old['first'] and data['initial'][:2]==old['initial']
    same=[]
    for i,rank in enumerate(data['ranks']):
        assert rank['material']==old['ranks'][i%2]['material']
        if i<2:
            for k in ('stream','batch0','initial'):
                assert rank[k]==old['ranks'][i][k]
            a,b=data['actions'][i],old['actions'][i]
            for k in ('seed','before','after','update'):
                assert a[k]==b[k],k
            same.append(sum(u==v for u,v in zip(a['actions'],b['actions'],strict=True)))
    assert len({r['stream'] for r in data['ranks']})==4
    return dict(control=digest(path),paired_action_states=32,identical_action_batches=same)
