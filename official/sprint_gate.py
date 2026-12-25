"""Translate two fully checked independent trials into a single permitted training setting."""
import json
import math
from hashlib import sha256
from pathlib import Path
import sys
from capacity_order import decide_source,parameters,MODEL,NAMES,LIMITS,FORMAL
from capacity_stats import PAIRS,SEED
from stream_stats import tag

CODE='a119813d937039a4765e0d3ba59cd3e982e972f934d8a5366461374a94da3a6f'
OLD='5406e5f6c51e495ad84f4f2f44bd293fb864b4ebdfaddc02a57ede61c95bf605'


def decide_cap(r,source,pin):
    assert r['mode']=='formal' and r['version']==CODE and r['count']==288 and r['trial']
    assert tuple(r['arms'])==NAMES and r['source']==source and r['decision']==pin
    assert r['early']==parameters(source)[1]
    assert [(t['index'],t['rank']) for t in r['records']]==[
        (i,j) for _,k in FORMAL for i in range(k,k+96) for j in (0,1)]
    z=r['stats']
    assert z['reps']==10000 and z['seed']==SEED and z['family']==10 and z['invalid']==0
    keys={tag(NAMES,i,j) for i,j in PAIRS}
    raw,adam=[z['scales'][k] for k in ('raw','adam')]
    for m in (raw,adam):
        assert m['defined'] and m['invalid']==0 and m['base']>0 and math.isfinite(m['base'])
        assert len(m['degenerate'])==10 and not any(m['degenerate'])
        assert set(m['differences'])==keys
        for row in m['differences'].values():
            lo,hi=row['joint']
            assert math.isfinite(lo) and math.isfinite(hi) and lo<=hi
    viable=[]
    for i,k in enumerate(NAMES):
        if i==2:
            continue
        needed=[tag(NAMES,i,q) for q in (-1,2)]
        if (all(raw['differences'][u]['joint'][1]<0 for u in needed) and
                not any(adam['differences'][u]['joint'][0]>0 for u in needed)):
            viable.append(k)
    best=min(viable,key=lambda k:(raw['differences'][k+'_minus_cap16']['joint'][1],
                                 NAMES.index(k)),default=None)
    assert z['viable']==viable and z['best']==best
    return LIMITS[NAMES.index(best)] if best else 16


def choice(source,cap):
    col,age=parameters(source)
    assert cap in LIMITS
    return dict(source=source,age=age,scorer=MODEL if col else OLD,frozen=cap,
                limit=5*cap//4,train=not (source=='old32' and cap==16))


def decision(folder):
    from trial_note import verify as score_check
    from capacity_note import verify as cap_check
    result={}
    saved={}
    seen=set()
    version={}
    for name in ('trial','capacity'):
        for phase in ('pilot','formal'):
            key=name+'76'+phase+'.json'
            data=(folder/key).read_bytes()
            saved[key]=sha256(data).hexdigest()
            r=json.loads(data)
            assert r['mode']==phase
            for k in ('policy','head','pin','risk','table','nets','fit','material','center','holdout','refit'):
                assert r[k]==version.setdefault(k,r[k]),k
            assert r['head']==OLD
            for row in r['records']:
                assert row['rng'] not in seen
                seen.add(row['rng'])
            if name=='trial':
                score_check(r)
            else:
                cap_check(r,source,pin)
        assert r['trial']==saved[name+'76pilot.json']
        if name=='trial':
            source=decide_source(r)
            pin=saved[key]
        else:
            result=choice(source,decide_cap(r,source,pin))
    for k,filename in [('holdout','refitHold76.json'),('refit','refitLog76.json')]:
        assert sha256((folder/filename).read_bytes()).hexdigest()==version[k]
    assert len(seen)==1168
    return dict(**result,records=saved,model=version)


if __name__=='__main__':
    assert len(sys.argv)==1
    print(json.dumps(decision(Path(__file__).resolve().parent),indent=2,allow_nan=False))
