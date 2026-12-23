"""Exercise the common sequence and distinguish action equality from shared randomness."""
from copy import deepcopy
import torch
from finish_audit import sequence
from finish_stream import first_actions,align
from target_training import fingerprint
from test_finish_build import rejects


def test():
    torch.manual_seed(12)
    u=torch.rand(5000,dtype=torch.float64)
    p=torch.full((128,),1./128,dtype=torch.float64)
    q=torch.arange(1.,129.,dtype=torch.float64)
    q/=q.sum()
    tapes=[]
    for arm,v,n in zip(('control','control','tree'),(p,q,q),(4611,4950,4731),strict=True):
        ids=torch.searchsorted(v.cumsum(0),u[:n],right=True)
        d=dict(uniforms=u[:n],seed=760152,after=[],total=n,versions=v[None],
               resets=torch.stack((torch.arange(n),ids),1))
        raw=dict(seed=152,p=p,q=v,first=ids[:4096],mode=arm,draw_summary=d)
        e=dict(mode=arm,uniform=v is p,table=fingerprint([p,v]),ratio=fingerprint([(p/v).float()]))
        z,k,first=sequence(raw,p,v,152,e)
        assert torch.equal(z,u[:n]) and torch.equal(k,ids)
        tapes.append((z.clone(),k.clone()))
        rejects(sequence,raw,p,v,153,e)
        rejects(sequence,raw,p,v,152,dict(e,table='a'*64))
        d['resets'][-1,1]+=1
        rejects(sequence,raw,p,v,152,e)
    r=align(tapes,0)
    assert r['common']==4611 and r['risk_common']==4731
    tapes[2][1][-1]+=1
    rejects(align,tapes,0)
    tapes[2][1][-1]-=1
    tapes[0][0][-1]=2.
    rejects(align,tapes,0)
    a=dict(seed=152,before=list(range(32)),after=list(range(1,33)),actions=list(range(32)))
    b=deepcopy(a)
    b['actions'][5]=-3
    z=first_actions(a,b)
    assert z['actions']['first_eight']==7 and z['after']['first_eight']==z['before']['first_eight']==8
    assert z['chain']==[31,31]
    b['actions'][0]=99
    rejects(first_actions,a,b)
    print('common uniforms, unequal reset lengths and action fingerprints checked')


if __name__=='__main__':
    test()
