"""Re-run the independent history, union and timing checks, including intentionally wrong assignments."""
import numpy as np
import torch
from test_sequence_run import test as simulate
from sequence_evidence import inspect,signature,compare,vector,POP


def unit(age):
    r,z=simulate(age)
    r['assignment']=signature(z['order'],z['origin'],z['task'])
    d=inspect(r,z,age,False)
    arms=d['use'].shape[1]
    x=vector(d)
    assert len(x)==3*(arms+1)
    for i in range(arms):
        for j in range(i):
            a=compare(d,i,j)
            b=compare(d,j,i)
            np.testing.assert_allclose(a,b[[0,2,1,4,3]][:,[1,0,5,6,7,2,3,4]],rtol=1.e-12)
            np.testing.assert_allclose((a[:,2:5]-a[:,5:8]).sum(0)/POP,x[3+3*i:6+3*i]-x[3+3*j:6+3*j],atol=1.e-11)
    def reject(obj,k,v):
        old=obj[k]
        obj[k]=v
        try:
            inspect(r,z,age,False)
        except AssertionError:
            return
        finally:
            obj[k]=old
        raise AssertionError(k)
    reject(r,'assignment','bad')
    p=z['panels'][-1]
    reject(p,'src',p['src'].roll(1))
    reject(p,'dst',z['panels'][0]['dst'][:len(p['dst'])])
    reject(p,'use',~p['use'])
    reject(p,'steps',p['steps']+1)
    reject(p,'scores',2*p['scores'])
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    for e in (0,8,16,24):
        unit(e)
    print('Rank order, unique sources, separate schedules, clock sign reversal and negative tests OK')
