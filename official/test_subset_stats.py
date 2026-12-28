"""Recompute every ratio by enumerating the different-pool products."""
import numpy as np
from subset_stats import quantities,summary,passed


def arrays(g,u,h):
    m=g.mean(3)
    w=np.mean(np.square(g-m[:,:,:,None]).sum(-1),3)
    v=u.mean(3)
    a=v.mean(2)
    order=np.square(u[:,:,:,0]-u[:,:,:,1]).sum(-1).mean(2)/2
    spread=np.square(v-a[:,:,None]).sum(-1).mean(2)
    second=np.square(u).sum(-1).mean((2,3))
    def gram(x):
        d=x@x.swapaxes(-2,-1)
        return [d,x@x.sum(0).swapaxes(-2,-1)-d]
    return [*gram(m),w,h],[*gram(a),order,spread,second]


def direct(g,u,h):
    n=len(g)
    def pop(x):
        return sum(a@b.T for j,a in enumerate(x) for k,b in enumerate(x) if j!=k)/(n*(n-1))
    p=pop(g[:,0].mean(2))
    v=np.square(g[:,0]).sum(-1).mean((0,2))-np.diag(p)
    mc=v+h.mean(0)
    sampled=np.square(g[:,1]).sum(-1).mean((0,2))-np.diag(pop(g[:,1].mean(2)))
    vals={}
    def same(a,b,stem,t,r):
        bias=t[a,a]+t[b,b]-2*t[a,b]
        vals[stem+'projection']=100*(t[a,b]/t[b,b]-1)
        vals[stem+'orthogonal']=100*(t[a,a]-t[a,b]**2/t[b,b])/r[b]
        vals[stem+'bias2']=100*bias/r[b]
        return bias
    for t,i,k in [('XC_',2,0),('XB_',2,1),('BC_',1,0)]:
        bias=same(i,k,t,p,v)
        vals[t+'draw_variance']=100*(sampled[i]/sampled[k]-1)
        vals[t+'bound']=100*np.square(g[:,0,i].mean(1)-g[:,0,k].mean(1)).sum(-1).mean()/v[k]
        for name,f in [('sweep_',v),('mini_',mc)]:
            vals[t+name+'variance']=100*(f[i]/f[k]-1)
            vals[t+name+'mse']=100*((f[i]+bias)/f[k]-1)
    p=pop(u.mean((2,3)))
    a,b=u[:,:,:,0],u[:,:,:,1]
    v=np.square(u).sum(-1).mean((0,2,3))-np.diag(p)
    w=np.square(a-b).sum(-1).mean((0,2))/2
    e=np.sum((a-a.mean(2,keepdims=True))*(b-b.mean(2,keepdims=True)),axis=-1).mean((0,2))
    group=np.square(u.mean(3)-u.mean((2,3),keepdims=True).squeeze(3)).sum(-1).mean((0,2))-3*w/8
    # Independent check using covariance of two repeats plus residual dispersion.
    perm_mean=w/8
    between=np.square(u.mean((2,3))).sum(-1).mean(0)-np.diag(p)-perm_mean
    np.testing.assert_allclose(v,between+w+group)
    np.testing.assert_allclose(group-e,(np.square((a-b)-(a-b).mean(2,keepdims=True)).sum(-1).mean((0,2)))/4-3*w/8)
    vals['adam_BC_variance']=100*(v[1]/v[0]-1)
    for k,t in enumerate(('adam_XC_','adam_XB_')):
        bias=same(2,k,t,p,v)
        for label,r in [('group',group),('pool',between),('permutation',w),('variance',v)]:
            vals[t+label]=100*(r[2]-r[k])/v[k]
        vals[t+'mse']=100*((v[2]+bias)/v[k]-1)
    return vals


def main():
    rng=np.random.default_rng(9811)
    n=13
    g=rng.normal(size=(n,2,3,4,15))+1.
    h=rng.uniform(size=(n,3))
    u=rng.normal(size=(n,3,4,2,17))*.007+.0014
    u+=np.linspace(.001,.002,3)[None,:,None,None,None]
    values,_,missing=quantities(*arrays(g,u,h))
    assert not missing and len(values)==44
    for j in range(n+1):
        ix=np.arange(n)!=j-1
        expected=direct(g[ix],u[ix],h[ix])
        assert values.keys()==expected.keys()
        np.testing.assert_allclose([v[j] for v in values.values()],[expected[k] for k in values],
                                   rtol=1.e-8,atol=1.e-9)
    actual=summary(*arrays(g,u,h),draws=1000)
    assert actual['critical']>1. and len(actual['rows'])==44
    table={k:dict(lo=-70,hi=-60) for k in values}
    for key in ('XC_projection','adam_XC_projection'):
        table[key]=dict(lo=-9.,hi=1.)
    assert passed(table)['candidate'] and passed(table)['update_half']
    for name,end in [('XC_mini_variance',-50),('XC_sweep_mse',-50),('XC_bound',5),
                     ('XB_mini_mse',0),('adam_XB_mse',0),('adam_XC_variance',0)]:
        assert not passed({**table,name:dict(hi=end)})['candidate']
    for key in ('XC_projection','adam_XC_projection'):
        assert not passed({**table,key:dict(lo=-10.)})['candidate']
    g-=g.mean(0)
    u-=u.mean(0)
    values,_,miss=quantities(*arrays(g,u,h))
    assert set(miss)=={a+'_'+k for a in ('XC','XB','BC','adam_XC','adam_XB')
                       for k in ('projection','orthogonal')}
    assert len(values)==34
    print('all 44 contrasts, 13 delete-one replays, singular axes and thresholds passed')


if __name__=='__main__':
    main()
