"""Test the three-way difference with tied scores and repeated initial-state slots."""
import numpy as np
from cooldown_bands import analyze,select


def panel():
    shape=(5,5,20)
    rows={}
    for e,methods in select(69).items():
        for m in methods:
            rows[m+str(e-1)]=np.zeros(shape,dtype=np.int8)
            rows[m+str(e)]=np.zeros(shape,dtype=np.int8)
        # High block: two half-weight lanes in each cluster. Other block: eight whole + two halves.
        u,p,t=methods
        rows[u+str(e-1)][:,:,2]=1
        rows[u+str(e)][:,:,0]=1
        rows[u+str(e)][:,:,10]=2
        rows[p+str(e-1)][:,:,1]=2
        rows[p+str(e)][:,:,12]=2
        rows[t+str(e-1)][:]=rows[u+str(e-1)]
        rows[t+str(e)][:]=rows[u+str(e)]
        rows[t+str(e)][0,0,10]=0
    w=np.zeros(shape)
    w[:,:,[0,1,10,11]]=.5
    slots=np.broadcast_to(np.repeat(np.arange(2),10),shape)
    return rows,slots,w


def check():
    d,s,w=panel()
    a=analyze(d,s,w,69,100)
    assert a['family']==['plain59','tree59','plain65','tree65','plain69','tree69']
    for k in ('plain59','tree59'):
        assert all({j:v for j,v in a['results'][k].items() if j not in ('end','names')}==
                   {j:v for j,v in a['results'][k[:-2]+str(t)].items() if j not in ('end','names')} for t in (65,69))
    p=a['results']['plain59']
    assert p['groups']['high']['before']['net']==-12.5
    assert p['groups']['high']['after']['net']==25
    assert p['groups']['other']['before']['net']==12.5
    assert p['groups']['other']['after']['net']==0
    assert p['groups']['whole']['change']['net']==25
    assert p['groups']['high']['change']['less_safety']==12.5
    assert p['groups']['high']['change']['less_timeout']==25
    assert abs(p['gap_10k']-10000*(37.5/50+12.5/450))<1.e-8
    # A second calculation samples whole clusters directly. The two sides share every draw.
    g=np.random.default_rng(7341)
    high=np.zeros((100,2))
    other=np.zeros_like(high)
    for i in range(5):
        for j in range(5):
            picks=g.integers(0,2,(100,2))
            lanes=(10*picks[:,:,None]+np.arange(10)).reshape(100,-1)
            for k,m in enumerate(('flowplain','flowtree')):
                def success(name,t):
                    return (d[name+str(t)][i,j][lanes]==0).astype(float)
                z=(success(m,59)-success('flatplain',59))-(success(m,58)-success('flatplain',58))
                high[:,k]+=(z*w[i,j][lanes]).sum(1)
                other[:,k]+=(z*(1-w[i,j][lanes])).sum(1)
    observed=np.array([p['gap_10k'],a['results']['tree59']['gap_10k']])
    gap=(high/50-other/450)*10000
    np.testing.assert_allclose(np.percentile(abs(gap-observed).max(1),95),a['radius'])
    for i,k in enumerate(('plain59','tree59')):
        np.testing.assert_allclose(a['results'][k]['individual'],np.percentile(gap[:,i],[2.5,97.5]))
        np.testing.assert_allclose(a['results'][k]['simultaneous'],observed[i]+a['radius']*np.array([-1,1]))
    # Holding relative performance unchanged makes every interaction exactly zero.
    for e,methods in select(69).items():
        for m in methods:
            d[m+str(e)]=d[m+str(e-1)].copy()
    a=analyze(d,s,w,69,100)
    assert a['radius']==0 and all(x['gap_10k']==0 for x in a['results'].values())


if __name__=='__main__':
    check()
    print('joint draws, repeated slots, equal boundary weights, safety and timeout signs passed')
