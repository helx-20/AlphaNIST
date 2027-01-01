"""Recover 240 effects independently from synthetic archived pools, including all deletions."""
import numpy as np
from six_noise_stats import COLUMNS,analyze,ARMS,SEED


def synthetic(n=10):
    rng=np.random.default_rng(225101)
    sd=list(np.linspace(.025,.055,8))
    magnitude=np.array([.9,1.,1.1,1.2])[:,None,None,None,None,None]
    terms=rng.normal(size=(4,n,2,6,4,8))*magnitude
    baseline=rng.normal(size=(4,n,2,8))
    move=rng.normal(size=(4,n,6,8))*.012
    move[:,:,1,3]+=.12
    terms[:,:,:,1,0,3]+=20
    grad=terms.sum(4)+baseline[:,:,:,None,:]
    raw=np.concatenate([terms,grad[:,:,:,:,None]],4)
    x=np.concatenate([raw.mean(2),move[:,:,:,None]],3)
    records=[]
    for h in range(4):
        group=[]
        for i in range(n):
            pools=[]
            for r in (0,1):
                y=raw[h,i,r]
                arms={m:z.tolist() for m,z in zip(ARMS,y,strict=True)}
                pools.append(dict(noise=dict(sd=sd,arms=arms,full=baseline[h,i,r].tolist())))
            group.append(dict(pools=pools,noise=dict(gap=0.,grad=grad[h,i].mean(0).tolist(),move=move[h,i].tolist())))
        records.append(group)
    return records,x


if __name__=='__main__':
    groups,x=synthetic()
    d=analyze(groups,500)
    assert d['direction']['W_4']==1 and d['peak']==0 and len(d['items'])==240
    t=x[:,:,1:]-x[:,:,:1]
    jack=np.empty_like(t)
    for h in range(4):
        for i in range(10):
            z=[np.delete(a,i,0).mean(0) if j==h else a.mean(0) for j,a in enumerate(t)]
            jack[h,i]=np.mean(z,0)
    ci=(jack.mean(1,keepdims=True)-jack)*np.sqrt(.9)
    se=np.linalg.norm(ci.reshape(40,-1),axis=0)
    multiplier=np.random.default_rng(SEED).normal(size=(500,40))
    point=t.mean((0,1)).reshape(-1)
    c=float(np.quantile(np.abs(multiplier@(ci.reshape(40,-1)/se)).max(1),.95))
    np.testing.assert_allclose(c,d['critical'],rtol=1.e-12)
    i=0
    for m in ARMS[1:]:
        for key in COLUMNS:
            for j in range(8):
                item=d['items'][m+'_'+str(1+j)+'_'+key]
                np.testing.assert_allclose([item['point'],item['se'],item['lo'],item['hi']],
                                           [point[i],se[i],point[i]-c*se[i],point[i]+c*se[i]],atol=1e-12)
                i+=1
    groups[0][0]['pools'][0]['noise']['arms']['H'][2][5]+=.3
    try:
        analyze(groups,500)
    except AssertionError:
        pass
    else:
        raise AssertionError('altered term passed')
    print('240 paired deltas and all delete-one intervals verified, corrupted term rejected')
