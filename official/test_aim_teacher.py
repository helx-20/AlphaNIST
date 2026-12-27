"""One shared reference, eight repeated copies of a synthetic policy and clustered slots."""
import numpy as np
from aim_teacher import analyze,TAGS,SEED,means


def main():
    r=np.random.default_rng(23)
    slots=np.broadcast_to([1,1,1,2,2,3,4,5,5,8],(5,5,10)).copy()
    y=r.integers(0,3,size=slots.shape)
    group=r.integers(0,3,size=(*slots.shape,6))
    z=group.repeat(8,axis=-1)
    row=analyze(y,z,slots,200)
    assert row['family']==12
    rng=np.random.default_rng(SEED)
    sim=np.zeros((200,6))
    for bank,idx in enumerate(slots):
        for t,v in enumerate(idx):
            keys=np.unique(v)
            data=(group[bank,t]==0).astype(float)-(y[bank,t,:,None]==0)
            for k,pick in enumerate(rng.choice(keys,(200,len(keys)))):
                sample=np.concatenate([data[v==p] for p in pick])
                sim[k]+=4*sample.mean(0)
    val=100*((group==0).mean((0,1,2))-(y==0).mean())
    se=sim.std(0,ddof=1)
    q=np.quantile(np.abs((sim-val)/se).max(1),.95)
    np.testing.assert_allclose(row['critical'],q,rtol=0,atol=2e-13)
    for i,name in enumerate(TAGS):
        v=row['items'][name+'_eight']
        assert row['items'][name+'_last']==v
        np.testing.assert_allclose([v['se'],v['pp']],[se[i],val[i]],rtol=0,atol=1e-12)
    m=means(np.arange(48.))
    assert m['P_eight']==3.5 and m['L_last']==45.5
    z[0,0,0,0]=3
    try:
        analyze(y,z,slots,100)
    except AssertionError:
        pass
    else:
        raise AssertionError
    print('teacher: shared reference, all windows, resampling, trial states verified')


if __name__=='__main__':
    main()
