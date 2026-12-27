"""Direct row products, calibration, replicated-cluster and shift identities."""
import torch
import numpy as np
from hist_axis import reduce_rows,projection,grams,calibrate,factor
from hist_stats import packed,weighted,decision,KEYS,analyze


def direct(x,d):
    ans=x.clone()
    for i in (0,4,8,14,18):
        sl=slice(i,i+4)
        z=d[sl]
        if z.norm()==0:
            continue
        ans[:,sl]=x[:,sl]@(.25*torch.eye(4,dtype=x.dtype)+.75*torch.outer(z,z)/(z@z))
    return ans


def main():
    torch.set_num_threads(1)
    torch.manual_seed(29)
    rand=lambda *s:torch.randn(*s,dtype=torch.double)
    shapes=((3,4),(2,),(2,4),(1,))
    d=rand(23)
    d[4:8]=0
    x=rand(96,23)+.3
    u=reduce_rows(x,shapes,projection(d,shapes))
    torch.testing.assert_close(u,direct(x,d))
    torch.testing.assert_close(u[:,4:8],x[:,4:8],rtol=0,atol=0)
    torch.testing.assert_close(u[:,12:14],x[:,12:14],rtol=0,atol=0)
    torch.testing.assert_close(reduce_rows(x,shapes,projection(-3*d,shapes)),u)
    law=calibrate(x,shapes,d)
    for j in range(4):
        i=j*24
        a=x[i:i+24]
        h=torch.cat([x[:i],x[i+24:]]).sum(0)
        ns=[]
        for b in (a,direct(a,d),direct(a,h)):
            q=a@b.T
            ns.append(q[~torch.eye(len(q),dtype=torch.bool)].sum().item())
        np.testing.assert_allclose(law['folds'][j],ns)
    assert factor(2,-1)['fallback'] and factor(-1,-1)['fallback'] and factor(0,3)['alpha']==1
    assert not factor(10,2)['fallback'] and factor(10,2)['alpha']==4 and factor(10,20)['alpha']==1
    val=rand(192,23)+.15
    sc=rand(23).exp()
    h=x.sum(0)
    gram=grams(val,shapes,d,h,law,sc,3)
    sums=packed(gram)
    w=np.r_[3,1,0,1,0,2,np.zeros(186)]
    results=weighted(sums,w[None])[0]
    for k,scale in enumerate((torch.ones_like(sc),sc)):
        u=val*scale
        i,j=np.where((w[:,None]*w>0)&~np.eye(len(w),dtype=bool))
        mult=w[i]*w[j]
        prod=lambda a,b:np.average((a*b).sum(1).numpy(),weights=mult)
        var=lambda z:prod(z[i]-z[j],z[i]-z[j])/2
        v=var(u)
        a=8*prod(u[i],u[j])/v
        target=[a]
        for tag,axis in [('moment',d),('history',h)]:
            z=direct(val,axis)*law[tag]['alpha']*scale
            b=8*prod(u[i],z[j])/v
            c=8*prod(z[i],z[j])/v
            t=z-u
            p=8*prod(t[i],t[j])/v
            r=var(z)/v
            y=z*(a/b)
            s=y-u
            e=var(y)/v
            pe=8*prod(s[i],s[j])/v
            target.extend([b,c,b-a,p,r,r+p,a*c-b*b,(e-.5)*b*b,(e+pe-.5)*b*b])
        np.testing.assert_allclose(results[k],target,atol=1.e-11,rtol=1.e-10)
    try:
        weighted(sums,np.eye(192)[0:1])
    except AssertionError:
        pass
    else:
        raise AssertionError('self counted')
    ok={k:dict(lower=1.,upper=.1,value=.5) for k in KEYS}
    ok['a'].update(upper=2.,value=1.2)
    for k in ('D','D_bias'):
        ok['history_'+k]['upper']=-.1
    assert decision(ok,'history')['all_pass']
    ok['history_mse']['upper']=.5
    assert not decision(ok,'history')['all_pass']
    ok['history_b']['lower']=0.
    assert not decision(ok,'history')['identified']
    trial=analyze(sums,16)
    assert trial['family']==38
    print('HISTORY AXIS OK')


if __name__=='__main__':
    main()
