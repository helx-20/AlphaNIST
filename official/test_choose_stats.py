"""Independently resample raw matched lanes, including non-uniform repeats per slot."""
import numpy as np
from itertools import product
from choose_stats import SEED, CODES, KEYS, order, analyze, verdict, draw_by_task, contrast


def direct(y,slots):
    rng=np.random.default_rng(SEED)
    out=np.zeros((5,100,y.shape[-1]))
    for bank,labels in zip(y,slots,strict=True):
        for i,(v,keys) in enumerate(zip(bank,labels,strict=True)):
            names=np.unique(keys)
            for j,draw in enumerate(rng.choice(names,size=(100,len(names)))):
                rows=np.concatenate([v[keys==item] for item in draw])
                out[i,j]+=rows.mean(0)*20
    return out


def explicit(raw,cool):
    # P M MR U L
    forecast={}
    windows={'88':[0],'92':[1]} if cool else {'first':range(4),'second':range(4,8),'full':range(8)}
    for w,idx in windows.items():
        m=[sum(raw[...,1+5*j+i] for j in idx)/len(idx) for i in range(5)]
        p,b,r,v,z=m
        q=[v-r,z-r,z-v,v-b,z-b,v-p,z-p]
        for k,value in zip(KEYS,q,strict=True):
            forecast[k+'_'+w]=value
    return forecast


def test():
    rng=np.random.default_rng(801)
    keys=np.broadcast_to(np.array([1,0,2,2,2,5,0]),(5,5,7))
    for cool in (False,True):
        y=rng.integers(0,3,size=(*keys.shape,len(order(cool))))
        z=direct(y==0,keys)
        np.testing.assert_allclose(draw_by_task(y==0,keys,100),z,atol=1.e-12)
        x=explicit((y==0).mean((0,1,2))*100,cool)
        result=analyze(y,keys,100,cool)
        assert result['seed']==SEED and result['slots']==100 and result['family']==len(x)
        samples=explicit(z.mean(0),cool)
        stats=[]
        for k,v in result['items'].items():
            np.testing.assert_allclose(v['pp'],x[k],atol=1.e-12)
            se=np.std(samples[k],ddof=1)
            np.testing.assert_allclose(v['se'],se,atol=1.e-12)
            stats.append(np.abs(samples[k]-x[k])/se)
        np.testing.assert_allclose(result['critical'],np.quantile(np.max(stats,axis=0),.95))
        assert (result['status'] is None)==cool
        null=analyze(np.zeros_like(y),keys,100,cool)
        assert null['critical'] is None
        assert all(v['direction']=='undefined' for v in null['items'].values())
    for a,b,c,d,e in product((False,True),repeat=5):
        data={k+'_full':{'direction':'positive' if on else 'unresolved'}
              for k,on in zip(('U_MR','U_P','L_MR','L_P','L_U'),(a,b,c,d,e),strict=True)}
        assert verdict(data)==dict(U=a and b,L=c and d,less_successful_reads=data['L_U_full']['direction'])
    print('Two resampling families, 35 estimates, two joint intervals and 32 decisions verified')


if __name__=='__main__':
    test()
