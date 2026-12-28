"""Check all delete-one contrasts against explicit cross-pool pairing and scale changes."""
import numpy as np
from balance_update_projection import calculate,simultaneous,scores


def full_vectors():
    rng=np.random.default_rng(80886)
    x=rng.standard_normal((10,3,4,2,18))+rng.standard_normal((1,1,1,1,18))
    norm=lambda a:(a*a).sum(-1)
    groups=x.mean(3)
    avg=groups.mean(2)
    selfmat=avg@avg.transpose(0,2,1)
    other=avg@(avg.sum(0)-avg).transpose(0,2,1)
    order=norm(x[:,:,:,0]-x[:,:,:,1]).mean(2)/2
    dispersion=norm(groups-avg[:,:,None]).mean(2)
    second=norm(x).mean((2,3))
    rows=[dict(self=d,other=o,order=w,dispersion=z,second=h)
          for d,o,w,z,h in zip(selfmat,other,order,dispersion,second,strict=True)]
    table,ratios=calculate(rows)
    assert set(ratios)==set('CR') and len(table)==10
    for skip in range(-1,len(x)):
        pick=[i for i in range(len(x)) if i!=skip]
        a=np.mean([avg[i]@avg[j].T for i in pick for j in pick if i!=j],axis=0)
        v=norm(x[pick]).mean((0,2,3))-a.diagonal()
        for k,c in enumerate('CR'):
            p=a[k,k]/v[k]
            q=a[k,2]/v[k]
            scale=p/q
            var=v[2]*scale**2/v[k]-1
            dist=np.array([avg[i,2]*scale-avg[i,k] for i in pick])
            bias=np.mean([u@w for i,u in enumerate(dist) for j,w in enumerate(dist) if i!=j])/v[k]
            actual=[table[c+'_'+s][skip+1] for s in ('p','q','delta','variance','mse')]
            np.testing.assert_allclose(actual,[p,q,q-p,q**2*var,q**2*(var+bias)],atol=2e-14)
    result=simultaneous(table,draws=151)
    assert result['n']==len(x) and result['critical']>0
    g=np.array([[[2.,0.,4.],[0.,1.,0.],[4.,0.,8.]]])
    z,_=scores(g,np.array([[1.,1.,4.]]))
    for w in ('variance','mse'):
        assert z['C_'+w][0]==0
    assert z['R_q'][0]==0
    g[0,1,2]=.1
    try:
        scores(g,np.ones((1,3)))
    except AssertionError:
        pass
    else:
        raise AssertionError('asymmetry')
    print('all projection, orthogonal bias and delete-one checks passed')


if __name__=='__main__':
    full_vectors()
