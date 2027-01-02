"""Verify 182 outputs from the pinned two-bank launch and read the independent training traces."""
from pathlib import Path
import json
import sys

import numpy as np
from bridge_stats import groups
from onset_bundle import check,PIN,digest,NAMES
from onset_stats import analyze,ARMS,MODES,STEPS


def evaluator(where):
    check(where)
    assert all(f[:-3] not in sys.modules for f in NAMES)
    sys.path.insert(0,str(where))
    import bridge_rules as rule
    from bridge_read import load_verified
    assert Path(rule.__file__).resolve().parent==where
    assert Path(sys.modules['bridge_read'].__file__).resolve().parent==where
    return rule,load_verified


def collect(root,where,series,only=None):
    rule,load=evaluator(where)
    assert tuple(rule.CONFIRM)==(2458200,2458300)
    assert root.is_absolute()
    stamps={}
    def verified(name,code,i):
        seed=rule.CONFIRM[i]
        card='o'+str(i)
        row,data=load(root,name,code,seed,card)
        assert row['spec']['implementation']==PIN
        folder=rule.location(root,name,code,seed,card)
        stamps[name+'_'+code+'_'+card]=[digest(folder/'proof.json'),row['sha'],row['spec']['new'],
                                          row['used'],row['new'],row['actions']]
        return row,data
    if only is not None:
        i,name,code=only
        row,data=verified('base','old',i)
        z,d=verified(name,code,i)
        assert row['initial']==z['initial'] and np.array_equal(d['slots'],data['slots'])
        return z['counts'],z['used'],z['spec']['level']
    trace=json.loads(series.read_bytes())
    assert set(trace)==set(ARMS)
    old=[verified('base','old',i) for i in range(2)]
    ids=groups(np.stack([q['slots'] for _,q in old]))
    base=groups(np.stack([q['y'] for _,q in old]))
    assert ids.shape==base.shape==(2,5,4096)
    results={}
    for arm in ARMS:
        for t,mark in zip(STEPS,trace[arm]['series'],strict=True):
            name=arm+str(113000+t)
            ref=rule.source(root,name)
            assert mark['iteration']==113000+t and ref['sha']==mark['sha'] and mark['adam']==ref['adam']
            for c in MODES:
                y=[]
                for i,(before,b) in enumerate(old):
                    after,a=verified(name,c,i)
                    assert before['initial']==after['initial'] and np.array_equal(a['slots'],b['slots'])
                    assert before['scales'][0]==after['scales'][0]
                    assert np.allclose(after['scales'][1],np.asarray(mark['sd'])*.4,rtol=2e-7,atol=0)
                    assert after['spec']['level']==(-1. if c=='new' else .24924233555793762)
                    y.append(a['y'])
                results[t,arm,c]=groups(np.stack(y))
    assert len(stamps)==182
    ans=analyze(ids,base,results)
    return dict(**ans,files=stamps,trace=digest(series),implementation=PIN,
                threshold=.24924233555793762,source=rule.EVAL,model=rule.ORIGINAL,
                banks=rule.CONFIRM,risk=rule.RISK,grid=old[0][0]['spec']['grid'])


if __name__=='__main__':
    assert len(sys.argv) in (4,6)
    root,where=map(lambda x:Path(x).resolve(),sys.argv[1:3])
    if len(sys.argv)==6:
        print(collect(root,where,None,(int(sys.argv[3]),sys.argv[4],sys.argv[5])))
    else:
        folder=Path(sys.argv[3])
        ans=collect(root,where,folder/'betaPath144_114.json')
        from bridge_rules import write
        print('ONSET',ans['episodes'],ans['paired']['family'],ans['paired']['critical'],
              write(folder/'onset144.json',ans))
