"""Independent direct contrasts for constant and state corrections."""
import numpy as np
from control_stats import TESTS,scores,describe,COUNT
from control_check import shape


def fixture():
    rng=np.random.default_rng(711356)
    z=[]
    truth=[]
    fit=dict(constant=.4,weighted=.15)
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
        for jx,(a,b) in zip('NMKB',((0.,0.),(.15,0.),(.4,0.),(0.,1.)),strict=True):
            def moment(y):
                return ((y[:,:,0]-a*y[:,:,1]-b*y[:,:,2])**2).sum((0,2))
            base=moment(raw)/nr
            extra=moment(forks)/nc
            j[jx+'0']=steps/nr*base
            j[jx+'1']=(steps/nr+73./nc)*(base-extra)
        contrasts=[]
        for key in TESTS:
            if key=='B1-uniform':
                contrasts.append(j['B1']*nr**2/uniform[0]/uniform[1:]-1.)
            elif key=='interaction':
                contrasts.append((j['B1']-j['N1']-j['B0']+j['N0'])/j['N0'])
            else:
                x,y=key.split('-')
                contrasts.append((j[x]-j[y])/j['N0'])
        truth.append(contrasts)
    return fit,np.stack(z),np.stack(truth)


def run():
    fit,data,v=fixture()
    gap,_,*_=scores(data,fit)
    np.testing.assert_allclose(gap,v,rtol=1.e-9,atol=1.e-12)
    out=describe(data,fit,True)
    assert out['stats']['defined']==28 and out['stats']['family']==28
    assert describe(data[:4],fit,False)['stats'] is None
    stats=describe(data,dict(constant=.15,weighted=.15),True)['stats']
    assert stats['values']['B1-K1']==stats['values']['B1-M1']
    stats=describe(data,dict(constant=0.,weighted=0.),True)['stats']
    assert stats['values']['K0-N0']['raw']['joint'] is None
    for n in (0,1,2):
        y=data.copy()
        if n==0:
            y[4,8]+=1
        elif n==1:
            y[4,9]+=1
        else:
            y[4,17]=np.nan
        try:
            scores(y,fit)
        except AssertionError:
            continue
        raise AssertionError('did not reject malformed sums')
    print('Four controls, direct moments, interaction, uniform transport and 28 contrasts verified.')


if __name__=='__main__':
    run()
