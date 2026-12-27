import numpy as np
from gae_stats import pack,weighted,STEPS,inference,decision


def test():
    rng=np.random.default_rng(910409)
    for n in [2,5,14]:
        v=rng.normal(size=(2,n,3,17))
        rows=np.c_[rng.integers(30,60,n),rng.integers(3900,6000,n),rng.uniform(10.,300.,(n,6))]
        gram=np.einsum('miaj,mkbj->maibk',v,v)
        bits=pack(gram)
        weights=rng.integers(0,5,(8,n))
        weights[:,0]=2
        weights[:,1]=1
        v0,s=weighted(rows,bits,weights)
        for a,freq in enumerate(weights):
            tot=freq@rows
            cost=tot[1]/tot[0]
            for m in (0,1):
                base=tot[2+3*m:5+3*m]/tot[0]
                numerator=np.zeros((3,3))
                den=0.
                for i in range(n):
                    for j in range(n):
                        if i!=j:
                            numerator+=(v[m,i]@v[m,j].T)*(freq[i]*freq[j])
                            den+=freq[i]*freq[j]*rows[i,0]*rows[j,0]
                x=numerator*STEPS/(den*cost*base[0])
                np.testing.assert_allclose(s[a,m],base)
                h=x[0,0]
                terms=[h]
                for b in (1,2):
                    q,z=x[0,b],x[b,b]
                    w=base[b]/base[0]
                    bias=z+h-2*q
                    terms.extend([w-1,q,z,bias,q-h,w*h*h-q*q/2,h*z-q*q,w-1+bias])
                np.testing.assert_allclose(terms,v0[a,m],atol=1.e-11,rtol=1.e-11)
        # Identical source blocks cannot contribute even if they occur five times.
        try:
            weighted(rows,bits,np.eye(n)[:1]*5.)
        except AssertionError:
            pass
        else:
            raise AssertionError('self product')
        for i in range(n):
            gram[:,:,i,:,i]+=100
        np.testing.assert_array_equal(bits,pack(gram))
    def curve(x,d=.01):
        return dict(value=x,lower=x-d,upper=x+d)
    q=dict(a=curve(.4),half_b=curve(.25),half_change=curve(-.87),half_Q=curve(.002,.001),
           half_D=curve(.13*.4**2-.5*.25**2,.0095))
    r=decision(q,'half')
    assert r['matched_halved'] and not r['mse_halved']
    q['half_b']['lower']=0.
    assert not decision(q,'half')['eligible']
    x=rng.normal(size=(2,192,3,9))+1.
    v=x.transpose(0,2,1,3).reshape(2,-1,9)
    p=pack((v@v.transpose(0,2,1)).reshape(2,3,192,3,192))
    z=np.c_[rng.integers(350,610,192),rng.integers(29000,37000,192),rng.uniform(1.,5.,(192,6))]
    a=inference(z,p,129)
    assert a['family']==34 and a['critical']>1.5
    print('GAE_STATS_OK')


if __name__=='__main__':
    test()
