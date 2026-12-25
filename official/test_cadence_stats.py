"""Check each clock, totals, all masks and paired directions without using the simulator."""
import numpy as np
import torch
from cadence_order import NAMES,CHECK,CLOCK
from cadence_check import VerifyCadence
from cadence_stats import aggregate,inference,gate
from stream_evidence import inspect,vector
from test_stream_evidence import mock


def test():
    r,f,j=mock(32,dense=True)
    def replay():
        return inspect(r,f,j,32,None,False,VerifyCadence(),checks=CHECK,clock=CLOCK)
    q=replay()
    assert (q['ms']==[8,8,16,32]).all()
    z=aggregate([q])
    assert z['nominal']==128 and z['union']==r['union']
    for i,k in enumerate(NAMES):
        y=z['schedules'][k]
        assert y['n']==r['counts'][i] and y['ms_per_check']==1.
        assert sum(x['n'] for x in y['by_phase'])==y['n']
        assert all((t['n']==0 or (2*n%(8,8,4,2)[i]==(0,4,0,0)[i])) for n,t in enumerate(y['by_phase']))
    for data,k,v in [(f['panels'][2],'score_ms',0.),(f['panels'][-2],'limits',[0]*4),
                     (f['panels'][-1],'t',416),(f,'steps',f['steps']+1)]:
        prev=data[k]
        data[k]=v
        try:
            replay()
        except AssertionError:
            pass
        else:
            raise AssertionError(k)
        data[k]=prev
    raw=vector(q)
    assert (raw>0.).all()
    rng=np.random.default_rng(1963)
    sample=rng.uniform(.95,1.05,size=(3,96,17))*raw
    v=inference(sample,800)
    assert v['family']==10 and not v['invalid']
    d=sample.sum((0,1))
    for k,metric in enumerate(('raw','adam')):
        a=v['scales'][metric]
        assert a['critical']>0.
        scores={'none':1.}
        for i,n in enumerate(NAMES):
            scores[n]=(1+d[5+i*3]/d[4]*d[0]/d[1])*(1-d[6+i*3+k]/d[4]*d[0]/d[2+k])
        for key,b in a['differences'].items():
            p,t=key.split('_minus_')
            np.testing.assert_allclose(scores[p]-scores[t],b['value'],rtol=1.e-10,atol=1.e-12)
            b['joint']=[-1.,-.01]
    assert gate(v)['viable']==['four','two']
    v['scales']['raw']['differences']['four_minus_shift']['joint'][1]=0.
    assert gate(v)['viable']==['two']
    v['scales']['adam']['differences']['two_minus_eight']['joint']=[.01,.02]
    assert gate(v)['viable']==[]
    v['scales']['adam']['defined']=False
    assert gate(v)['viable'] is None
    flat=inference(np.broadcast_to(raw,sample.shape),100)
    assert flat['viable'] is None
    print('CADENCE_STATS_OK',r['counts'])


if __name__=='__main__':
    torch.set_num_threads(2)
    test()
