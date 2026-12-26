"""Recompute the full objective and all nine limits from raw observations."""
from failure_design import *
from failure_group import pack
from tempfile import TemporaryDirectory


def toy(k):
    rng=np.random.default_rng(596+k)
    g=np.repeat(np.arange(30),2)
    r=np.full(30,1./30)
    p=np.full(len(g),1./len(g))
    q=r[g]*np.tile([.49,.51],30)
    h=q if k==1 else r[g]*np.tile([.31,.69],30)
    a=dict(base=ACTIVE[1],actual=ACTIVE[k],index='synthetic',names=list(LABELS),
           labels=[(i//6,i%6,i%6) for i in range(30)],task_n=[52428]*4+[52432],
           n=[8000]*29+[30144],mass=r.tolist(),lower=(.53*r).tolist())
    rows=[]
    detail=[]
    raw=[]
    for i in range(96):
        u=rng.choice(len(g),size=1700,p=h)
        w=p[u]/h[u]
        t=rng.integers(20,126,len(u))
        f=rng.random(len(u))<(.1+.3*g[u]/30.)
        y=rng.choice(len(g),size=300,p=h)
        v=(p[y]/h[y])[:,None]**2*rng.uniform(.1,1.,size=(len(y),2))*np.column_stack([1.+g[y]/20.,2.-g[y]/25.])
        pool=u,t,w,f
        ref=y,v
        raw.append((u,t,w,f,y,v))
        block=pack(g,q/h,pool,ref,30)
        actual=pack(np.zeros_like(g),np.ones_like(h),pool,ref,1)
        rows.append(np.vstack((block,actual)))
        pa=np.zeros((3,4))
        for j,z in enumerate([~f,f]):
            pa[j]=[sum(z),t[z].sum(),w[z].sum(),w[z]@w[z]]
        en=np.zeros((3,13))
        en[0,[0,11,12]]=[len(y),*v.sum(0)]
        detail.append(dict(index=FIRST[k]+i,pool=pa.tolist(),counts=en.tolist()))
    d=dict(grouped=dict(**a,values=np.stack(rows).tolist()),rows=detail,version=CODE[k],
           center='X',mode='formal',policy='Y',table='ten' if k==1 else 'slot')
    return d,raw,g,q,h


def write(path,d):
    body=json.dumps(d,allow_nan=False).encode()
    path.write_bytes(body)
    return sha256(body).hexdigest()


def test(root):
    train=toy(1)[0]
    ten=write(root/RAW,train)
    lock=freeze(root,ten)
    fit_pin=write(root/FIT,lock)
    val,rows,g,q,h=toy(2)
    slot=write(root/VAL,val)
    report=review(root,ten,fit_pin,slot)
    rew=[q]+[q*np.asarray(lock['solutions'][s]['mass'])[g]*30. for s in CANDIDATES]+[h]
    obs=np.zeros((4,96,4))
    for i,(u,t,w,f,y,v) in enumerate(rows):
        for j,p in enumerate(rew):
            x=p/h
            obs[j,i,0]=np.mean(t*x[u])
            obs[j,i,1]=np.mean(w*w*f/x[u])
            obs[j,i,2:]=np.mean(v/x[y,None],axis=0)
    rng=np.random.default_rng(SEED)
    ids=rng.choice(96,(DRAWS,96))
    mean=np.concatenate((obs.mean(1,keepdims=True),np.stack([x[ids].mean(1) for x in obs])),axis=1)
    J=mean[:,:,:1]*mean[:,:,1:]
    delta=(J[1:]/J[0]-1.).transpose(1,0,2).reshape(DRAWS+1,9)
    se=delta[1:].std(0,ddof=1)
    z=np.percentile(np.max(np.abs(delta[1:]-delta[0])/se,axis=1),95.)
    np.testing.assert_allclose(z,report['intervals']['critical'],rtol=1.e-9)
    r=report['intervals']['rows']
    for i,n in enumerate(NAMES):
        v=delta[0,i]
        np.testing.assert_allclose([v,se[i],v-z*se[i],v+z*se[i]],
                                   [r[n]['value'],r[n]['se'],*r[n]['joint']],atol=1.e-11)
    for name,field in [(FIT,'policy'),(VAL,'mode'),(VAL,'center'),(VAL,'version')]:
        x=json.loads((root/name).read_bytes())
        old=(root/name).read_bytes()
        x[field]='wrong'
        pin=write(root/name,x)
        try:review(root,ten,pin if name==FIT else fit_pin,slot if name==FIT else pin)
        except AssertionError:pass
        else:raise AssertionError(field)
        (root/name).write_bytes(old)
    print('Frozen design, independent transport, native slot law, nine exact limits and four corruptions checked')


if __name__=='__main__':
    with TemporaryDirectory() as folder:
        test(Path(folder))
