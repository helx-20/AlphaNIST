import numpy as np
from endpoint_bands import terms,compute


def test():
    slots=np.arange(25*10).reshape(5,5,10)//2
    w=np.zeros_like(slots,float)
    w[:,:,0:2]=.5
    y=np.zeros_like(w,int)
    panel={m:y.copy() for t in terms(65) for m in t[-2:]}
    panel['growplain65'][:,:,0]=1
    panel['growtree65'][:,:,3]=2
    r=compute(panel,w,slots,65,100)
    assert len(r['rows'])==7 and len(terms(69))==12
    a,b=r['rows'][2:4]
    assert (a['first'],a['second'])==('even65','growplain65')
    assert a['high']['net']==a['other']['net']==-12.5
    assert (b['high']['less_timeout'],b['other']['less_timeout'])==(0,-25)
    assert all(x['joint'][0]<=x['difference']<=x['joint'][1] for x in r['rows'])
    for m,n in zip(r['rows'][2:4],r['rows'][5:7]):
        assert m['difference_ci']==n['difference_ci']
    assert all(x['difference']==0 for x in r['rows'][:2])
    print('Endpoint groups, sign, fractional boundary and repeated slots passed')


if __name__=='__main__':
    test()
