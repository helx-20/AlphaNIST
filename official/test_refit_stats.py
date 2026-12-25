"""Audit every price selection, cohort denominator, interaction and veto."""
import numpy as np
import torch
from refit_order import NAMES
from test_stream_evidence import mock
from test_stream_stats import sample
from stream_stats import normalize,product,tag
from stream_evidence import inspect,vector
from refit_check import Replay
from refit_stats import aggregate,inference,PAIRS


def replay():
    r,f,j=mock(8,True)
    q=inspect(r,f,j,8,None,False,Replay())
    d=aggregate([q,q])
    assert d['union']==2*r['union']
    for i,name in enumerate(NAMES):
        v=d['schedules'][name]
        assert 2*r['counts'][i]==v['n'] and v['n']+v['short']+v['blocked']==d['quota']
        assert sum(row['n'] for row in v['by_phase'])==v['n']
    panel=f['panels'][1]
    def rejected():
        try:
            inspect(r,f,j,8,None,False,Replay())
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
    a[...,5:]+=np.array([[0,0,0],[0,5,20],[0,10,28],[0,20,-40.]]).ravel()
    rec=inference(a,900)
    assert rec['family']==11 and rec['best']=='new32' and rec['viable']==['old8','new32']
    assert rec['scales']['adam']['worse']==['new8']
    m=normalize(a.sum((0,1)))
    vals=m[3:].reshape(4,3)
    for j,metric in enumerate(('raw','adam')):
        c,v=m[0],m[1+j]
        out=rec['scales'][metric]['differences']
        diff=(c+vals[:,0])*(v-vals[:,1+j])/(c*v)-1.
        for u,w in PAIRS:
            np.testing.assert_allclose(out[tag(NAMES,u,w)]['value'],diff[u]-(diff[w] if w>=0 else 0.),atol=1.e-12)
        np.testing.assert_allclose(out['interaction']['value'],(diff[3]-diff[2])-(diff[1]-diff[0]),atol=1.e-12)
    a[...,4]=0
    assert inference(a,300)['invalid']==301


if __name__=='__main__':
    torch.set_num_threads(2)
    replay()
    stats()
    print('Independent schedule reconstruction, signed gates, 11 contrasts, stale evidence and interaction OK')
