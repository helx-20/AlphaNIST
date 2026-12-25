"""Replay logged decisions, accounting identities and both sides of the diagnostic."""
import numpy as np
import torch
from copy import deepcopy
from pace_order import CLOCK,CHECK,LAST,NAMES
from pace_check import VerifyPace,focus,left_boundary
from pace_stats import aggregate,inference,verdict,PAIRS
from stream_evidence import inspect,vector
from stream_stats import tag
from test_stream_evidence import mock


def reject(action):
    try:
        action()
    except AssertionError:
        return
    raise AssertionError('corruption accepted')


def fixture(span):
    r,f,j=mock(8,variant=True,pace=True,span=span)
    rec=dict(new=r['births'])
    def replay():
        q=inspect(r,f,j,8,None,False,VerifyPace(3,1),checks=CHECK,clock=CLOCK,limit=32)
        h=rec.copy()
        out=focus(r,q,j,h)
        assert (h['new'],h['full'])==(r['focus'],r['births'])
        return out
    q=replay()
    assert r['focus']!=r['births'] and r['focus']==q['denominator']
    assert q['usage'].shape==(16,4,6)
    assert (q['usage'][:,1,0]<=16).all()
    assert q['usage'][:,1,0].sum()==r['counts'][0]
    z=aggregate([q])
    assert z['nominal']==128 and z['union']==r['union']
    top=z['schedules']
    assert top['shared']['plan']==top['eight']['n']
    assert z['openings']==q['denominator']
    assert sum(z['mismatch'])==4
    for i,k in enumerate(NAMES):
        t=top[k]
        assert t['n']==r['counts'][i] and sum(x['n'] for x in t['by_phase'])==t['n']
        assert t['n']+t['blocked']+t['short']+t['space']==t['plan']
        assert all(u['n']==0 or (2*n)%(8,4,4,2)[i]==0 for n,u in enumerate(t['by_phase']))
    if span==47:
        for data,k,v in [(f['panels'][-2],'limits',[0]*4),(f['panels'][-2],'plan',[0]*4),
                         (f['panels'][-1],'t',LAST),(f,'steps',f['steps']+1),
                         (f['panels'][-3],'k',99),(r,'focus',r['births'])]:
            prev=data[k]
            data[k]=v
            reject(replay)
            data[k]=prev
        bad=deepcopy(q)
        bad['usage'][0,1,0]+=1
        reject(lambda:aggregate([bad]))
    return q


def tests():
    q=dict(id=np.array([12,14,14]),age=np.array([35,22,30]),c_before={(0,0)},
           use=np.array([[0,1,0,0],[0,0,1,0],[0,1,0,0]],dtype=bool))
    assert left_boundary(q,[12])==1
    reject(lambda:left_boundary(q,[13]))
    reject(lambda:left_boundary(dict(q,age=np.array([35,31,30])),[12]))
    reject(lambda:left_boundary(dict(q,c_before={(0,0),(1,0)}),[12,14]))
    parts=[fixture(i) for i in (47,61,93,115,144)]
    a=aggregate(parts)
    assert a['openings']==sum(q['denominator'] for q in parts)
    raw=np.stack([vector(t) for t in parts]).sum(0)
    assert (raw>0.).all()
    x=np.random.default_rng(18100).uniform(.8,1.2,size=(3,96,17))*raw
    t=inference(x,600)
    assert t['family']==len(t['direction'])==10 and not t['invalid']
    for i,j in PAIRS:
        k=tag(NAMES,i,j)
        for scale in ('raw','adam'):
            assert k in t['scales'][scale]['differences']
        for pair,want in [((1,1),1),((0,1),0),((-1,1),0),((-1,0),-1),((1,-1),0)]:
            u=deepcopy(t)
            for metric,p in zip(('raw','adam'),pair,strict=True):
                u['scales'][metric]['differences'][k]['joint']=[p-.2,p+.2]
            assert verdict(u)[k]==want
    t['scales']['raw']['defined']=False
    assert verdict(t) is None
    zero=np.broadcast_to(raw,x.shape).copy()
    assert inference(zero,500)['direction'] is None
    print('PACE_STATS_OK: five ledgers, age and space caps, matched offers, 10 changes and null case')


if __name__=='__main__':
    torch.set_num_threads(2)
    tests()
