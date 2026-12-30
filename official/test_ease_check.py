"""Audit arm direction, omission of ALL repeats of a selected slot, masks and paired resampling."""
import numpy as np
from ease_check import GROUP,keysets,report,compile_rows,boot,triple


def run():
    g=np.random.default_rng(920)
    sid=np.repeat(np.arange(200),1+np.arange(200)%4)
    m=sid.size
    marks=np.zeros(m,bool)
    marks[[3,55]]=True
    o=g.integers(0,6,size=(m,3))
    z=dict(sid=sid,selected=marks,task=sid%5,near=sid%3==0,out=o)
    groups=keysets(z)
    ans=report(z,dict(phase='pilot'))
    assert groups['seen'].sum()>2
    for key in GROUP:
        ids=np.flatnonzero(groups[key])
        x=ans['panels'][key]
        assert x['delta']==sum((int(o[i,1]==0)-int(o[i,j]==0))/2 for i in ids for j in (0,2))
        for i,j in [(0,1),(2,1),(0,2)]:
            for v,w in np.ndindex(6,6):
                assert x['cross'][str(i)+str(j)][v][w]==sum((o[l,i],o[l,j])==(v,w) for l in ids)
    c,h=compile_rows(z,groups)
    assert len(c)==200 and c[:,0].sum()==m
    r=boot(c,h,101)
    rng=np.random.default_rng(120667)
    out=[]
    for n in (50,50,1):
        draws=[]
        for t in range(5):
            q=np.flatnonzero(np.arange(200)%5==t)
            draws.append(q[rng.integers(len(q),size=(n,len(q)))])
        for draw in np.hstack(draws):
            w=np.bincount(draw,minlength=200)[sid]
            a,b,k=(o==0).astype(float).T
            out.append([100*w[m].dot(d[m])/w[m].sum() for d in (b-(a+k)/2,k-a) for key in GROUP for m in [groups[key]]])
    v=np.array([x['delta'] for x in r['tests'].values()])
    err=np.std(out,axis=0,ddof=1)
    np.testing.assert_allclose(err,[x['se'] for x in r['tests'].values()])
    np.testing.assert_allclose(np.quantile(np.abs((out-v)/err).max(1),.95),r['critical'])
    payload={k:dict(code=o[:,j],p=np.zeros((m,13)),eps=np.zeros((m,8)),raw=np.zeros((m,8))) for j,k in enumerate([0,2,4])}
    np.testing.assert_array_equal(triple(payload),o)
    for name in ('eps','raw','p'):
        payload[2][name][15,0]=1
        try:
            triple(payload)
        except AssertionError:
            pass
        else:
            raise AssertionError(name)
        payload[2][name][15,0]=0
    print('paired outcomes, four masks, 101 bootstrap draws and mismatch checks OK')


if __name__=='__main__':
    run()
