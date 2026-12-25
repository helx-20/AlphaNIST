"""Cost attribution diagnostic on the same measured fork lists, with a joint paired bootstrap."""
from pathlib import Path
import numpy as np
import sys,json
from task_credit_stats import calc,source,AXES,VERSIONS,SEED

LABELS=('local_rj','local_net','change')


def allocation(z):
    global_net=calc(z)[0][:,-1]
    n=z[:,:,0].sum(1)
    m=z[:,:,4].sum(1)
    c=z[:,:,1]/n[:,None]
    v=z[:,:,2:4]/n[:,None,None]
    d=z[:,:,18]/m[:,None]
    g=z[:,:,19:21]/m[:,None,None]
    assert (c>0.).all() and ((v-g)>0.).all() and (d>=0).all()
    f=c/c.sum(1,keepdims=True)
    b=d/c
    w=(v-g)/c[:,:,None]
    t=v.sum(1)
    local=((v-g)*(1.+b[:,:,None])-v)/t[:,None,:]
    gap=(local-global_net).sum(1)
    # Weighted covariance over the five task contributions.
    db=b-(f*b).sum(1,keepdims=True)
    dw=w-(f[:,:,None]*w).sum(1,keepdims=True)
    cov=((f*db)[:,:,None]*dw).sum(1)
    np.testing.assert_allclose(gap,cov*c.sum(1,keepdims=True)/t,rtol=1.e-10,atol=1.e-12)
    return np.stack([local[:,4],local.sum(1),gap],1),dict(
        local=local[0].tolist(),difference=(local[0]-global_net[0]).tolist(),share=f[0].tolist(),
        burden=b[0].tolist(),intensity=(w[0]*c[0].sum()/t[0]).tolist())


def analyze(data):
    assert tuple(data) in (('current','ten'),tuple(VERSIONS))
    gen=np.random.default_rng(SEED)
    point={}
    steps={}
    for law,x in data.items():
        assert x.shape==(288,5,21)
        sims=np.zeros((10000,105))
        for a in np.split(x.reshape(288,105),3):
            sims+=gen.multinomial(96,np.full(96,1/96.),size=len(sims))@a
        x=np.concatenate((x.sum(0,keepdims=True),sims.reshape(-1,5,21)))
        a,detail=allocation(x)
        point[law]=detail
        for j,label in enumerate(LABELS):
            steps[law+'_'+label]=a[:,j]
    for j,left in enumerate(data):
        for right in list(data)[:j]:
            steps[left+'_minus_'+right]=steps[left+'_change']-steps[right+'_change']
    t=np.stack(list(steps.values()),1)
    v=t[0]
    sd=t[1:].std(0,ddof=1)
    assert np.isfinite(t).all() and sd.min()>1.e-12
    k=float(np.quantile(np.abs((t[1:]-v)/sd).max((1,2)),.95))
    rows={}
    for j,name in enumerate(steps):
        rows[name]={}
        for a,metric in enumerate(AXES):
            y,s=float(v[j,a]),float(sd[j,a])
            rows[name][metric]=dict(value=y,se=s,joint=[y-k*s,y+k*s])
    return dict(seed=SEED,draws=10000,family=int(sd.size),critical=k,parts=point,rows=rows)


def run(folder,stage):
    assert stage in ('ten','slot')
    inputs={}
    data={}
    for law in VERSIONS:
        data[law],inputs[law]=source(folder,law)
        if law==stage:
            break
    return dict(stage=stage,inputs=inputs,stats=analyze(data))


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),indent=1,allow_nan=False))
