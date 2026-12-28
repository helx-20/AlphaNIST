import numpy as np
from energy_stats import quantities,summary,passed


def test():
    rng=np.random.default_rng(108)
    g=rng.normal(size=(17,2,3,4,13))
    g[:,0]+=np.ones((1,1,1,13))
    h=rng.uniform(size=(17,3))
    m=g.mean(3)
    d=m@m.swapaxes(-1,-2)
    o=m@m.sum(0).swapaxes(-1,-2)-d
    w=np.mean(((g-m[:,:,:,None])**2).sum(-1),axis=-1)
    table,p,missing=quantities(d,o,w,h)
    assert not missing and len(table)==24
    for j in range(18):
        a=g if not j else np.delete(g,j-1,axis=0)
        energy=h if not j else np.delete(h,j-1,axis=0)
        x=a.mean(3)
        mu=x[:,0]
        u=(mu.sum(0)@mu.sum(0).T-np.sum(mu@mu.transpose(0,2,1),axis=0))/(len(a)*(len(a)-1))
        v=np.var(x,axis=0,ddof=1).sum(-1)+np.var(a,axis=3).sum(-1).mean(0)
        if not j:
            np.testing.assert_allclose(u,p['products'])
            np.testing.assert_allclose(v[0]+energy.mean(0),p['mini'])
        for label,i,k in [('EC',2,0),('EB',2,1),('BC',1,0)]:
            diff=mu[:,i]-mu[:,k]
            bias=(np.square(diff.sum(0)).sum()-np.square(diff).sum())/(len(a)*(len(a)-1))
            ref=dict(bias2=100*bias/v[0,k],projection=100*(u[i,k]/u[k,k]-1),
                     draw_variance=100*(v[1,i]/v[1,k]-1),
                     bound=100*np.square(diff).sum()/(len(a)*v[0,k]))
            for name,z in [('sweep',v[0]),('mini',v[0]+energy.mean(0))]:
                ref[name+'_variance']=100*(z[i]/z[k]-1)
                ref[name+'_mse']=100*((z[i]+bias)/z[k]-1)
            for key,estimate in ref.items():
                np.testing.assert_allclose(estimate,table[label+'_'+key][j],atol=1.e-9)
    data=summary(d,o,w,h,1000)
    assert data['critical']>1 and len(data['rows'])==24
    ok=dict(lo=-70,hi=-62)
    checks={k:ok for k in table}
    checks['EC_projection']=dict(lo=-9,hi=0)
    checks['EC_bound']=dict(lo=1,hi=4)
    assert passed(checks)['candidate']
    for name,end in [('EC_sweep_mse',-50),('EC_mini_variance',-50),('EB_mini_mse',0),('EC_bound',5)]:
        assert not passed({**checks,name:dict(hi=end)})['candidate']
    assert not passed({**checks,'EC_projection':dict(lo=-10)})['candidate']
    centered=m[:,0]-m[:,0].mean(0,keepdims=True)
    mm=m.copy()
    mm[:,0]=centered
    dd=mm@mm.swapaxes(-1,-2)
    oo=mm@mm.sum(0).swapaxes(-1,-2)-dd
    assert len(quantities(dd,oo,w,h)[2])==3
    print('24 paired quantities, 17 delete-one estimates, gates and nonpositive denominators passed')


if __name__=='__main__':
    test()
