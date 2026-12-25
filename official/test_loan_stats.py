"""Replay logged decisions, accounting identities and both sides of the diagnostic."""
import numpy as np
import torch
from copy import deepcopy
from loan_order import CLOCK,CHECK,LAST,NAMES
from loan_check import VerifyLoan,focus,boundaries
from loan_stats import aggregate,inference,verdict,PAIRS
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
    r,f,journal=mock(8,variant=True,loan=True,span=span)
    rec=dict(new=r['births'])
    def replay():
        q=inspect(r,f,journal,8,None,False,VerifyLoan(),checks=CHECK,clock=CLOCK,limit=64,borrow=True)
        h=rec.copy()
        out=focus(r,q,journal,h)
        assert (h['new'],h['full'])==(r['focus'],r['births'])
        return out
    q=replay()
    assert r['focus']!=r['births'] and r['focus']==q['denominator']
    assert q['usage'].shape==(8,4,6)
    assert q['usage'][:,:,0].sum(0).tolist()==[128,128,128,256]
    z=aggregate([q])
    assert z['union']==r['union']<=640
    top=z['schedules']
    assert z['openings']==q['denominator']
    assert sum(x['n'] for x in z['band_detail'])==top['large']['n']
    mean=np.array(z['mean'])
    c,v=mean[0],mean[1:3]
    y=mean[-3:]
    value=lambda w:(1+w[0]/c)*(1-w[1:]/v)-1
    for j,k in enumerate(('raw','adam')):
        np.testing.assert_allclose(sum(z['by_band']['shared'][k]),value(y)[j],atol=1.e-12)
        for i,row in enumerate(z['band_detail']):
            reduced=y-np.array(row['real'])/z['openings']
            np.testing.assert_allclose(z['by_band']['drop'][k][i],value(y)[j]-value(reduced)[j],atol=1.e-12)
    for i,k in enumerate(NAMES):
        t=top[k]
        assert t['n']==r['counts'][i] and sum(x['n'] for x in t['by_phase'])==t['n']
        assert t['n']+t['blocked']+t['short']+t['space']==t['plan']
        assert all(u['n']==0 or (4*n)%(8,8,4,8)[i]==0 for n,u in enumerate(t['by_phase']))
    if span==47:
        for data,k,v in [(f['panels'][-2],'limits',[0]*4),(f['panels'][-2],'plan',[0]*4),
                         (f['panels'][-1],'t',LAST),(f,'steps',f['steps']+1),
                         (f['panels'][-3],'k',99),(r,'backward','high'),(f['panels'][1],'eligible',[0]*4),(r,'refs',r['refs']+1),(r,'focus',r['births'])]:
            prev=data[k]
            data[k]=v
            reject(replay)
            data[k]=prev
        bad=deepcopy(q)
        bad['usage'][0,1,0]+=1
        reject(lambda:aggregate([bad]))
    return q


def tests():
    # B can have a window-only selection when D already took it before FIRST.
    q=dict(id=np.array([12,14,14]),age=np.array([35,22,30]),warm=[set(),set(),set(),{(0,0)}],
           final=[set(),{(0,0),(1,0)},set(),{(0,0),(1,0)}],
           use=np.array([[0,1,0,0],[0,0,0,1],[0,1,0,0]],dtype=bool))
    assert boundaries(deepcopy(q),[12,14])[1].tolist()==[1,0,0,1,0,0,1]
    reject(lambda:boundaries(deepcopy(q),[12,15]))
    reject(lambda:boundaries(dict(q,age=np.array([35,31,30])),[12,14]))
    reject(lambda:boundaries(dict(q,warm=[set() for _ in range(4)]),[12,14]))
    parts=[fixture(i) for i in (47,61,93,115,144)]
    a=aggregate(parts)
    assert a['openings']==sum(q['denominator'] for q in parts)
    raw=np.stack([vector(t) for t in parts]).sum(0)
    assert (raw>0.).all()
    x=np.random.default_rng(23100).uniform(.8,1.2,size=(3,96,17))*raw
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
    print('LOAN_STATS_OK: five ledgers, nested sets, marginal ranks, 10 changes and null case')


if __name__=='__main__':
    torch.set_num_threads(2)
    tests()
