"""Identify terminal flags and step numbers shared across fixed checkpoints. No slot IDs exported."""
from pathlib import Path
import sys,json
import numpy as np
from hundred_phase import code,batch,SEEDS,digest,FLAGS,mode,ARMS
from hundred_shared import breakdown


def at(root,k):
    f=Path(f'hundredPhase{k}.json')
    h=Path(f'hundredShared{k}.json')
    cert=json.loads(h.read_bytes())
    assert cert['inputs'][f.name]==digest(f)
    proof=json.loads(f.read_bytes())
    assert k==proof['end']==cert['end']
    refs={}
    for name,want in proof['refs'].items():
        path=Path(name)
        assert digest(path)==want
        refs[name]=json.loads(path.read_bytes())
    assert set(proof['ages'])==set(range(88,k+1,4))
    names=[]
    lookup={}
    for r in refs.values():
        for n in r['order']:
            if n in lookup:
                assert all(x['models'][n]==y['models'][n] for x,y in zip(lookup[n]['records'],r['records'],strict=True))
            lookup[n]=r
    slots=None
    all_y=[]
    fields=[]
    for scaled in (True,False):
        for a in proof['ages']:
            for m in ARMS:
                n=code(a,m,scaled)
                names.append(n)
                outcome=[]
                facts=[]
                keys=[]
                for seed,row in zip(SEEDS,lookup[n]['records'],strict=True):
                    src=root/'fiveBanks'/str(seed)/(n+'.json')
                    assert row['seed']==seed and digest(src)==row['models'][n]['record']
                    trials=json.loads(src.read_bytes())['trials']
                    assert all(z['flags']==FLAGS and z['seed']==seed+i for i,z in enumerate(trials))
                    keys.append(batch([z['slots'] for z in trials]))
                    flags=np.stack([z['outcome'] for z in trials])
                    time=np.stack([z['length'] for z in trials])
                    y=batch(mode(flags,time))
                    outcome.append(y)
                    facts.append(np.stack([batch(time),batch(flags[...,0]),batch(flags[...,2])]))
                key=np.stack(keys)
                if slots is None:
                    slots=key
                np.testing.assert_array_equal(key,slots)
                all_y.append(np.stack(outcome))
                fields.append(np.stack(facts,axis=1))
    y=np.stack(all_y)
    assert len(set(names))==len(y)==len(proof['ages'])*6
    assert breakdown(y,slots)=={a:b for a,b in cert['analyses']['both_all'].items() if a!='n'}
    clock,abnormal,oob=np.moveaxis(np.stack(fields),1,0)
    masks={'always_first_contact':(y==1).all(0),'always_other_safety':(y==6).all(0),
           'always_time_out':(y==7).all(0),'always_failure':(y>0).all(0)}
    result={}
    for name,keep in masks.items():
        t=clock[:,keep]
        lo=np.min(t,axis=0)
        hi=np.max(t,axis=0)
        result[name]=dict(trials=int(keep.sum()),outside_all=int(oob[:,keep].all(0).sum()),
                          abnormal_ever=int(abnormal[:,keep].any(0).sum()),same_time=int((lo==hi).sum()),
                          last_step_at_most=[int((hi<=a).sum()) for a in [1,5,8,32,100,375]],
                          first_step_at_least=[int((lo>=a).sum()) for a in [1,6,9,33,101,375]])
    return dict(source=digest(h),end=k,order=names,masks=result)


if __name__=='__main__':
    print(json.dumps(at(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
