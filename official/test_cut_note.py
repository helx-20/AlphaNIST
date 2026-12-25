"""Exercise signed contributions, zero bins, denominator changes and the printed audit."""
from pathlib import Path
from copy import deepcopy
import json,sys
import numpy as np
from cut_edges import pair,summarize
from cut_verify import spec,verify_offsets,verify_stats,records,CODE,counters
from cut_note import render
from cut_stats import compare
from slot_score import inference,evaluate
from test_cut_edges import sample
from test_cut_stats import example
from test_proposal_note import reject,empty


def samples(rng,counts):
    block=np.repeat(np.arange(288),counts)
    n=len(block)
    steps=rng.integers(8,110,n)
    slots=rng.integers(0,100,n)
    values=rng.uniform(.5,1.3,(n,2))*[1.e4,1.e8]
    laws={k:rng.uniform(.7,1.25,100) for k in ('slot','deciles','uniform','original')}
    for p in laws.values():
        p/=p.sum()
    y=dict(block=block,steps=steps,slot=slots,values=values)
    res=[]
    for k,t,i in [('slot',spec.SLOT,1),('deciles',spec.NEW,4)]:
        x,d=evaluate(y,laws[k],laws)
        receipt=dict(columns=tuple(laws),fit=spec.FIT,review=spec.REVIEW,table=spec.SLOT,
                     actual=t,reference=n,totals=x.tolist(),diagnostic=d)
        data=dict(actual=t,detail=dict(reference=n),measure=np.c_[x[:,0],x[:,i:i+3]])
        np.testing.assert_array_equal(counters(receipt,data,i),x)
        receipt['diagnostic'][k]['means'][0]+=1.
        reject(counters,receipt,data,i)
        res.append(x)
    return res


def test(root):
    d=json.loads((root/'capacity76pilot.json').read_bytes())
    fake=deepcopy(d)
    fake.update(version=CODE,original=spec.OLD,actual=spec.SLOT,backward='highest')
    offset=spec.PILOT-d['records'][0]['index']
    for rec in fake['records']+fake['proofs']:
        rec['index']+=offset
    def check(x):
        return records(x,d,empty(),True,alternative=(spec.PILOT,spec.FORMAL,CODE,spec.SLOT))
    assert check(fake).shape==(4,17)
    reject(check,dict(fake,reverse=[]))
    reject(check,dict(fake,actual=spec.NEW))
    reject(check,dict(fake,backward='high'))
    rng=np.random.default_rng(9041)
    cases=[sample(rng,n) for n in (2,1,12,9,11,15,6,4)]
    full=np.stack([x for _,x in cases]).reshape(4,2,17).sum(1)
    old=example(rng)
    edge,release=summarize([pair(t,x) for t,x in cases],old,full)
    verify_offsets(old,full,edge,release)
    for k in ['zero','saved','contribution','impact','returned','cut']:
        z=deepcopy(release)
        r=z['32']['edge']['1']['offsets']['8']
        if k in ('contribution','returned'):
            r[k][1]+=1.
        elif k=='impact':
            r[k][0]['total']+=1.
        elif k=='cut':
            r[k]['raw']['max_share']=1.e8
        else:
            r[k]+=100000
        reject(verify_offsets,old,full,edge,z)
    slot,ten=samples(rng,np.arange(288)%8+34)
    a,b,x=[example(rng) for _ in range(3)]
    v=np.repeat(x[:,11:].reshape(288,2,1,3),3,axis=2)
    v[:,:,:,0]*=np.sort(rng.uniform(.1,1.,(288,2,3)),axis=2)
    v[:,:,:,1:]*=rng.uniform(-.6,1.,(288,2,3,2))
    v=v.reshape(288,18)
    s=dict(paired=inference(dict(ten=ten,slot=slot),seed=8025124),**compare(a,b,x,slot[:,7:10],v))
    assert all(g['valid'] for g in s.values())
    verify_stats(a,b,x,ten,slot,v,s)
    obj=dict(stats=s,detail=d['detail'],measure=d['measure'],release=release)
    page=render(obj,dict(reference=10))
    assert page.count('[')>=34 and page.count('余 32 步')==1 and 'nan' not in page
    s['direct']['rows']['uniform_16']['adam']['value']+=.1
    reject(verify_stats,a,b,x,ten,slot,v,s)
    for row in s.values():
        row['valid']=False
    assert '无法判定' in render(obj,dict(reference=10))
    print('Evidence, all 68 contrasts, extreme pairs, 4-way contribution sums, mixed signs and missing intervals checked')


if __name__=='__main__':
    test(Path(sys.argv[1]))
