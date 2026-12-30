"""Independent integration and explicit cross-pool products."""
import numpy as np
import torch
from scipy.integrate import quad
from scipy.special import ndtr
from response_gram import clipped,inner,limits
from response_stats import moment,rows,examine,PAIR,PANEL


def check():
    gen=np.random.default_rng(413)
    b=limits('cpu',.9).double()
    mu=torch.as_tensor(gen.normal(size=(24,8))*6.)
    sd=torch.as_tensor([.01,.03,.08,.15,.4,1.,2.,1.5],dtype=torch.double)
    y=clipped(mu,sd,b).numpy()
    for i,row in enumerate(mu.numpy()):
        for j,q in enumerate(row[:7]):
            s=float(sd[j])
            a=float(b[j])
            l=(-a-q)/s
            h=(a-q)/s
            p=quad(lambda t:(q+s*t)*np.exp(-t*t/2)/np.sqrt(2*np.pi),max(l,-16.),min(h,16.),
                   epsabs=1.e-12)[0] if h>-16. and l<16. else 0.
            p+=a*(ndtr(-h)-ndtr(l))
            np.testing.assert_allclose(p,y[i,j],atol=2.e-12,rtol=1.e-11)
        assert y[i,7]==row[7]
    for tag,arms in [(115,'PXS'),(116,'PRWC')]:
        n=13
        test=dict(match=dict(count=847,tasks=[100,117,250,200,180]),arms=list(arms),actor='fake',
                  part='formal',panel=PANEL,data={},elapsed_step_ids=list(range(10000*tag+1000,10000*tag+1000+n)))
        for name in ['safety','control']:
            raw=gen.normal(size=(n,len(arms),43))
            raw+=gen.normal(size=raw.shape[1:])
            block=inner(torch.as_tensor(raw))
            test['data'][name]=block
            v,m=moment(block)
            z,_=rows(block,list(arms),PAIR[tag])
            for i in range(-1,n):
                a=raw[np.arange(n)!=i]
                t=len(a)
                u=np.mean([x@y.T for j,x in enumerate(a) for k,y in enumerate(a) if j!=k],0)
                var=np.var(a,axis=0,ddof=1).sum(1)
                np.testing.assert_allclose(u,m[i+1],atol=1.e-12)
                np.testing.assert_allclose(var,v[i+1],atol=1.e-12)
                for pair in PAIR[tag]:
                    j,k=map(arms.index,pair)
                    diff=a[:,j]-a[:,k]
                    bias=sum(x@y for r,x in enumerate(diff) for s,y in enumerate(diff) if s!=r)/(t*(t-1))
                    along=sum(x@y for r,x in enumerate(diff) for s,y in enumerate(a[:,k]) if s!=r)/(t*(t-1))
                    x=var[j]-var[k]
                    np.testing.assert_allclose([z[pair+'_'+label][i+1] for label in ('var','bias','mse','along')],
                                               np.array([x,bias,x+bias,along])/var[k],atol=1.e-12)
        out=examine(test,tag,n,1000)
        assert out['family']==(24 if tag==115 else 48) and out['crit']>1.9
    print('168 scalar integrals, 504 comparisons of omitted-pool estimators, 24/48 terms verified')


if __name__=='__main__':
    check()
