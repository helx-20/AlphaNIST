"""Decompose the global variance by source task. Do not re-center or equalize within-task costs."""
from pathlib import Path
import json,sys
import numpy as np
from task_credit import compact,VERSIONS,CAPS,TASKS,CENTER,TRIAL
from proposal_interaction import costs
from stream_note import digest

SEED=76251233
AXES=('raw','adam')


def calc(z):
    assert z.ndim==3 and z.shape[1:]==(5,21) and np.isfinite(z).all()
    n=z[:,:,0].sum(1)
    m=z[:,:,4].sum(1)
    assert (n>0).all() and (m>0).all()
    c=z[:,:,1].sum(1)/n
    v=z[:,:,2:4]/n[:,None,None]
    h=z[:,:,5:].reshape(len(z),5,4,4).transpose(0,2,1,3)/m[:,None,None,None]
    cost=h[:,:,:,1].sum(2)
    gain=h[:,:,:,2:]
    assert np.isfinite(v).all() and (cost>=0).all()
    paid=cost[:,:,None,None]*v[:,None,:,:]
    saved=(c[:,None]+cost)[:,:,None,None]*gain
    ref=c[:,None]*v.sum(1)
    assert (ref>0).all()
    net=(paid-saved)/ref[:,None,None,:]
    initial,_,delta,ok=costs(compact(z))
    assert ok.all()
    np.testing.assert_allclose(initial,ref,rtol=1.e-10)
    np.testing.assert_allclose(net.sum(2),delta/initial[:,None,:],rtol=1.e-10,atol=1.e-12)
    return net,paid/ref[:,None,None,:],saved/ref[:,None,None,:],v/v.sum(1)[:,None,:]


def bootstrap(x,rng):
    assert x.shape==(288,5,21)
    out=np.zeros((10000,105))
    for t in np.split(x.reshape(288,105),3):
        out+=rng.multinomial(96,np.full(96,1/96.),size=len(out))@t
    return calc(out.reshape(-1,5,21))[0]


def fit(data):
    assert tuple(data) in (('current','ten'),tuple(VERSIONS))
    rng=np.random.default_rng(SEED)
    rows={}
    draws=[]
    for label,x in data.items():
        val,pay,save,v=calc(x.sum(0,keepdims=True))
        s=bootstrap(x,rng)
        total=x.sum(0)
        for j,k in enumerate(CAPS):
            if k!=32 and label!='current':
                continue
            by={}
            for i,t in enumerate(TASKS):
                counts=total[i]
                rec=dict(n=int(counts[0]),opens=int(counts[4]),pairs=int(counts[5+4*j]),
                         steps=float(counts[6+4*j]),active_pct=float(counts[6+4*j]/total[:,6+4*j].sum()))
                for m,a in enumerate(AXES):
                    rec[a]=dict(share=float(v[0,i,m]),paid=float(pay[0,j,i,m]),saved=float(save[0,j,i,m]),
                                value=float(val[0,j,i,m]))
                by[t]=rec
            rows[label+str(k)]=dict(net=val[0,j].sum(0).tolist(),by=by)
            draws.append(s[:,j])
    yy=np.stack(draws,axis=1)
    mu=np.asarray([[[r[a]['value'] for a in AXES] for r in z['by'].values()] for z in rows.values()])
    sd=yy.std(0,ddof=1)
    assert sd.shape==mu.shape and np.isfinite(yy).all() and sd.min()>1.e-12
    crit=float(np.quantile(np.abs((yy-mu)/sd).max((1,2,3)),.95))
    for j,z in enumerate(rows.values()):
        for i,t in enumerate(TASKS):
            for k,a in enumerate(AXES):
                h=float(sd[j,i,k])*crit
                r=z['by'][t][a]
                r.update(se=float(sd[j,i,k]),joint=[r['value']-h,r['value']+h])
    return dict(draws=len(yy),critical=crit,seed=SEED,family=int(sd.size),rows=rows)


def source(folder,law):
    _,_,stem,code,sig=VERSIONS[law]
    f=folder/f'creditParts76{law}.json'
    g=folder/(stem+'.json')
    a=json.loads(f.read_bytes())
    b=json.loads(g.read_bytes())
    assert digest(g)==a['source']
    assert a['law']==law and a['version']==b['version']==code and a['actual']==sig
    assert tuple(a['tasks'])==TASKS and tuple(a['caps'])==CAPS
    assert a['center']==b['center']['sha']==CENTER and a['decision']==b['decision']==TRIAL
    assert b['count']==288 and b['mode']=='formal' and b['source']=='new8'
    x=np.asarray(a['data'])
    assert x.shape==(288,5,21) and (x[:,:,[0,1,4]]>=0.).all()
    assert (x[:,:,5::4]>=0).all() and (x[:,:,6::4]>=x[:,:,5::4]).all()
    assert (x[:,:,6::4]<=350*x[:,:,5::4]).all()
    np.testing.assert_allclose(compact(x),b['measure'],rtol=1.e-10,atol=1.e-8)
    for k,v in enumerate(CAPS):
        assert x[:,:,5+4*k].sum()==b['detail']['schedules'][f'cap{v}']['n']
    return x,dict(file=f.name,sha=digest(f),origin=a['source'])


def run(folder,stage):
    assert stage in ('ten','slot')
    data={}
    keys={}
    for name in VERSIONS:
        data[name],keys[name]=source(folder,name)
        if name==stage:
            break
    return dict(stage=stage,inputs=keys,stats=fit(data))


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),indent=1,allow_nan=False))
