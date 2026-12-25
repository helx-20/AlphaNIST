"""Independent clock replay and scalar recomputation of the 26 simultaneous comparisons."""
import numpy as np
import torch
from drift_order import NAMES,SAME,PRICE,ACTOR
from drift_read import Review
from drift_fork_stats import compare,identical,KEYS,SEED
from refit_stats import aggregate
from stream_evidence import inspect,vector
from test_stream_evidence import mock
from test_drift_order import reject


def replay():
    rates=(PRICE,PRICE,15.,192.)
    for p in [rates,SAME]:
        r,z,j=mock(8,True,drift=p)
        def take():
            return inspect(r,z,j,8,None,False,Review(p),policy_digest=ACTOR)
        q=take()
        d=aggregate([q,q],names=NAMES,min_age=(32,8,8,8),head=(0,1,1,1))
        for i,n in enumerate(NAMES):
            s=d['schedules'][n]
            assert s['n']==2*r['counts'][i]
            assert s['n']+s['short']+s['blocked']==d['quota']
            np.testing.assert_allclose(s['pred'],q['pred'][q['use'][:,i],int(i>0)].sum(0)*2.)
        if p==SAME:
            assert len(identical(d))==3
            assert d['schedules']['new8']==d['schedules']['scale8']
        else:
            assert not identical(d)
        reject(lambda:inspect(r,z,j,8,None,False,Review(p)))
        z['panels'][3]['scores'][j.pool[1],2]+=.01
        reject(take)
        z['panels'][3]['scores'][j.pool[1],2]-=.01
        next(x['use'] for x in z['panels'] if len(x['use']))[0,2].logical_not_()
        reject(take)
    return vector(q)


def basic(row):
    c=row[1]/row[0]
    v=row[2:4]/row[0]
    pairs=[(0,-1),(1,-1),(2,-1),(3,-1),(1,0),(2,0),(3,0),(2,1),(3,1),(3,2)]
    gain=[]
    for d,r,a in row[5:].reshape(4,3)/row[4]:
        gain.append((1.+d/c)*(1.-np.array([r,a])/v)-1.)
    return np.stack([gain[i]-(gain[j] if j>=0 else 0.) for i,j in pairs],axis=1)


def run():
    torch.set_num_threads(2)
    x=replay()
    rng=np.random.default_rng(7681)
    before=x*rng.uniform(.90,1.10,(3,96,17))
    after=x*rng.uniform(.9,1.10,(3,96,17))
    for v in (before,after):
        v[:,:,[0,4]]=np.ceil(v[:,:,[0,4]])
    out=compare(before,after,(),150)
    assert out['used']==26 and out['critical'] and not out['degenerate']
    rng=np.random.default_rng(SEED)
    def draw(a):
        z=rng.multinomial(96,[1/96.]*96,size=(150,3))
        return np.stack([basic(a.sum((0,1)))]+[basic(sum(w@b for w,b in zip(row,a))) for row in z])
    left,right=draw(before),draw(after)
    vals=np.concatenate((right,right[:,:,[0,1,4]]-left[:,:,[0,3,6]]),2)
    s=vals[1:].std(0,ddof=1)
    k=np.quantile(np.abs((vals[1:]-vals[0])/s).max((1,2)),.95)
    np.testing.assert_allclose(out['critical'],k,rtol=1.e-9)
    for i,key in enumerate(KEYS):
        for j,m in enumerate(('raw','adam')):
            e=out['scales'][m][key]
            a=vals[0,j,i]
            np.testing.assert_allclose([e['value'],e['se'],*e['joint']],[a,s[j,i],a-k*s[j,i],a+k*s[j,i]],rtol=1.e-9,atol=1.e-11)
    after[:,:,14:]=after[:,:,11:14]
    assert compare(before,after,(),100)['critical'] is None
    same=compare(before,after,['scale8_minus_price8'],100)
    assert same['critical'] and same['used']==24 and same['verdict']['scale8_minus_price8'] is None
    reject(lambda:compare(before,after,['price8_minus_new8'],100))
    before[:,:,3]*=-1
    assert compare(before,after,(),100)['invalid']==101
    print('Transport schedules, original/repriced costs, 26 intervals, overlap and veto conditions OK')


if __name__=='__main__':
    run()
