"""Compare GPU allocation logic on CPU against full independent replay and exact products."""
import numpy as np
import torch
from capacity_order import NAMES,LIMITS,SOURCES,parameters
from test_stream_evidence import mock
from test_stream_stats import sample
from stream_stats import normalize,product,tag
from stream_evidence import inspect,vector
from capacity_check import Replay
from capacity_stats import aggregate,inference,PAIRS


def replay(name,span):
    _,low=parameters(name)
    r,f,j=mock(low,True,capacity=name,span=span)
    q=inspect(r,f,j,low,None,False,Replay(name,j.pool),limit=32)
    d=aggregate([q,q],name)
    assert d['union']==2*r['union']
    for i,cap in enumerate(NAMES):
        v=d['schedules'][cap]
        assert 2*r['counts'][i]==v['n'] and v['n']+v['short']+v['blocked']+v['lack']==16*LIMITS[i]
        assert sum(row['n'] for row in v['by_phase'])==v['n']
    assert d['quota']==2*q['capacity'][3]
    if span==48:
        assert d['quota']>2*128
    z=d['changes']['cap32_minus_cap16']['large_first']
    assert z['prewarm']['small']==2*q['warm'][2,3]
    assert z['same']['left']==z['same']['right']
    panel=f['panels'][1]
    def rejected():
        try:
            inspect(r,f,j,low,None,False,Replay(name,j.pool),limit=32)
        except AssertionError:
            return
        raise AssertionError('accepted changed selection or gradient evidence')
    panel['allowed'][0]+=1
    rejected()
    panel['allowed'][0]-=1
    panel['scores'][j.pool[0],1]+=1.
    rejected()
    panel['scores'][j.pool[0],1]-=1.
    first=next(z for z in f['panels'] if 'offset' in z and z['t']%32==0 and len(z['src']))
    f['parts'][first['offset'],1,1]=2.
    rejected()


def stats():
    x=vector(sample())
    rng=np.random.default_rng(38)
    a=np.tile(x,(3,96,1))
    assert inference(a,200)['viable'] is None
    a*=rng.uniform(.98,1.02,a.shape)
    a[...,4]=rng.integers(10,160,a.shape[:-1])
    a[...,5:]=rng.uniform(.85,1.15,(3,96,12))*np.tile([2.,11.,20.],4)
    a[...,5:]+=np.array([[0,5,20],[0,10,28],[0,0,0],[0,20,-40.]]).ravel()
    rec=inference(a,900)
    assert rec['family']==10 and rec['best']=='cap8' and rec['viable']==['cap4','cap8']
    assert rec['scales']['adam']['worse']==['cap32']
    m=normalize(a.sum((0,1)))
    vals=m[3:].reshape(4,3)
    for j,metric in enumerate(('raw','adam')):
        c,v=m[0],m[1+j]
        out=rec['scales'][metric]['differences']
        diff=(c+vals[:,0])*(v-vals[:,1+j])/(c*v)-1.
        for u,w in PAIRS:
            np.testing.assert_allclose(out[tag(NAMES,u,w)]['value'],diff[u]-(diff[w] if w>=0 else 0.),atol=1.e-12)
        assert len(out)==10 and 'interaction' not in out
    a[...,4]=0
    assert inference(a,300)['invalid']==301


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in SOURCES:
        for span in (144,48):
            replay(name,span)
    stats()
    print('All sources, low/full capacity, paired movements, prewarm, ten intervals, veto and evidence OK')
