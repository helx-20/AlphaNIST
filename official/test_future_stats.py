"""Independent direct contrasts for the two martingale corrections."""
import numpy as np
from future_stats import TESTS,scores,describe,COUNT
from control_check import shape


def fixture():
    rng=np.random.default_rng(711356)
    z=[]
    truth=[]
    for i in range(192):
        raw=rng.normal(size=(18,2,3,7))
        raw[:,:,0]+=raw[:,:,2]*.7+raw[:,:,1]*.2
        forks=raw[:3].copy()+rng.normal(size=(3,2,3,7))*.4
        G=np.einsum('iqjd,iqkd->iqjk',raw,raw)
        H=np.einsum('iqjd,iqkd->iqjk',forks,forks)
        shape(G,np.ones((len(raw),2)),G[:,:,0,0])
        nr=len(raw)
        nc=56
        u=G.sum(0)
        v=H.sum(0)
        steps=50*nr+3*i%7
        uniform=np.r_[steps+1,u[:,0,0]*1.07]
        row=np.r_[nr,steps,u[:,0,0],uniform,nc,u.ravel(),73.,v.ravel(),1.,2.,4.,5.]
        assert row.shape==(COUNT,)
        z.append(row)
        j={}
        for jx,(a,b) in zip(('N','B','H','BH'),((0.,0.),(1.,0.),(0.,1.),(1.,1.)),strict=True):
            def moment(y):
                return ((y[:,:,0]-a*y[:,:,1]-b*y[:,:,2])**2).sum((0,2))
            base=moment(raw)/nr
            extra=moment(forks)/nc
            j[jx+'0']=steps/nr*base
            j[jx+'1']=(steps/nr+73./nc)*(base-extra)
        contrasts=[]
        for key in TESTS:
            if key=='delta_H':
                contrasts.append((j['H1']-j['N1']-j['H0']+j['N0'])/j['N0'])
            elif key=='delta_BH':
                contrasts.append((j['BH1']-j['B1']-j['BH0']+j['B0'])/j['N0'])
            else:
                x,y=key.split('-')
                contrasts.append((j[x]-j[y])/j['N0'])
        truth.append(contrasts)
    return np.stack(z),np.stack(truth)


def run():
    data,v=fixture()
    gap,_,*_=scores(data)
    np.testing.assert_allclose(gap,v,rtol=1.e-9,atol=1.e-12)
    out=describe(data,True)
    assert out['stats']['defined']==32 and out['stats']['family']==32
    assert describe(data[:4],False)['stats'] is None
    for label in ('delta_H','delta_BH'):
        for scale,v in zip(('raw','adam'),np.sum(out['components'][label],0),strict=True):
            assert abs(out['stats']['values'][label][scale]['value']-v)<1.e-11
    flat=data.copy()
    for offset in (8,27):
        sub=flat[:,offset:offset+18].reshape(-1,2,3,3)
        sub[:,:,2,:]=0.
        sub[:,:,:,2]=0.
    x=describe(flat,True)['stats']
    assert not x['passed'] and not x['combined']
    assert x['values']['H1-N1']['raw']['joint'] is None
    for n in (0,1,2):
        y=data.copy()
        if n==0:
            y[4,8]+=1
        elif n==1:
            y[4,9]+=1
        else:
            y[4,17]=np.nan
        try:
            scores(y)
        except AssertionError:
            continue
        raise AssertionError('did not reject malformed sums')
    print('Four combinations, direct moments, interactions and 32 contrasts verified.')


if __name__=='__main__':
    run()
