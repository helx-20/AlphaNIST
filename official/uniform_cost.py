"""Two paired, simultaneous comparisons against the same uniform-opening/no-split estimator."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from variance_order import NAMES
from variance_stats import normalize,ratios,resample,simultaneous
from hermite_stats import calculate,old,KEYS,ROOM

ARMS=('none',*NAMES)
CONTROL=tuple('control_'+x for x in ARMS)
SEEDS=(94261229,95261229)


def check_inputs(z,u,alpha=None):
    """The two pools are independent. V minus G need not be positive in one block."""
    assert z.ndim==2 and np.isfinite(z).all() and len(z)>0
    if alpha is not None:
        assert np.isfinite(alpha) and z.shape[1]==ROOM
        h=z[:,6:].reshape(len(z),4,2,4)
        assert (h[...,2:]>=0.).all() and (h[:,0,:,2]>0.).all()
        assert (h[:,0,:,0]-2.*alpha*h[:,0,:,1]+alpha**2*h[:,0,:,2]>0.).all()
    a=z if alpha is None else old(z)
    assert a.ndim==2 and a.shape[1]==14 and u.shape==(len(a),5)
    assert np.isfinite(u).all() and (u>0.).all()
    count=a[:,0]
    assert (count>0.).all() and (u[:,3]<=count*2.0000001).all()
    assert (u[:,4]<=u[:,3]*2.0000001).all()
    ess=u[:,3]**2/(u[:,4]*count)
    assert (ess<=1.+1.e-10).all()
    y=normalize(a)
    c,g,r,_=ratios(y)
    assert np.isfinite(c).all() and np.isfinite(g).all() and np.isfinite(r).all()
    return a,count,ess,y,r


def totals(z,u,alpha=None):
    """Each row is a whole sample or a paired draw of the complete sample."""
    a,count,ess,y,relative=check_inputs(z,u,alpha)
    base=u[:,:3]/count[:,None]
    ju=base[:,0:1]*base[:,1:3]
    j0=y[:,0:1]*y[:,1:3]
    scale=j0/ju
    orig=np.concatenate((scale[:,:,None],scale[:,:,None]*(1.+relative)),2)
    if alpha is not None:
        cv=calculate(z,alpha)[0]
        names=('control',)+tuple('combined_'+n for n in NAMES)
        new=(1.+cv[:,:,[KEYS.index(q) for q in names]])*scale[:,:,None]
        alt=('control',)+tuple('control_given_'+n for n in NAMES)
        np.testing.assert_allclose(new,orig*(1.+cv[:,:,[KEYS.index(q) for q in alt]]),rtol=2.e-12)
        orig=np.concatenate((orig,new),2)
    assert (orig>0.).all() and np.isfinite(orig).all()
    return orig-1.,dict(n=int(count[0]),mean=float(u[0,3]/count[0]),ess_fraction=float(ess[0]),
                        uniform=base[0].tolist(),J_uniform=ju[0].tolist(),J_risk=j0[0].tolist())


def compare(data,move,alpha=None,reps=10000):
    n,d,names,seed=(288,14,ARMS,SEEDS[0]) if alpha is None else (192,ROOM,ARMS+CONTROL,SEEDS[1])
    assert data.shape==(n,d) and move.shape==(n,5)
    x=np.c_[data,move]
    # Check individual paired blocks as well as resampled aggregates.
    check_inputs(data,move,alpha)
    z=resample(x.reshape(-1,96,d+5),seed,reps)
    r,detail=totals(z[:,:d],z[:,d:],alpha)
    results=simultaneous(r,names,seed)
    assert results['family']==2*len(names)
    results['diagnostics']=detail
    return results


def read(path):
    b=path.read_bytes()
    return json.loads(b),sha256(b).hexdigest()


def inputs(directory,mode):
    assert mode in ('pilot','formal')
    f,sig=read(directory/('fv94'+mode+'.json'))
    u,moved=read(directory/('uniform94'+mode+'.json'))
    assert f['mode']==u['mode']==mode and f['arms']==list(NAMES)
    assert u['reference']==sig and len(f['records'])==f['count']*2
    assert u['cards']==[[r['index'],r['rank'],r['file'],r['reference']] for r in f['records']]
    assert 0.<u['limits'][0]<=u['limits'][1]<=2.00000001
    assert u['proposal']=='a8e49b195781e40a9e1a01ef3b994c82ddcb98f17ce0081c448cd198aa3e9fd8'
    x,move=map(np.array,(f['measure'],u['measure']))
    assert x.shape==(f['count'],14) and move.shape==(len(x),5)
    for i,r in enumerate(x):
        assert int(r[0])==sum(v[3] for v in u['cards'][2*i:2*i+2])
        assert int(r[4])==sum(v['new'] for v in f['records'][2*i:2*i+2])
    check_inputs(x,move)
    return x,move,sig,moved,u['limits']


def review(directory,mode):
    x,move,sig,moved,limits=inputs(directory,mode)
    if mode=='pilot':
        assert len(x)==4
        print('PILOT',len(x),int(x[:,0].sum()),sig,moved)
        return
    h,hsh=read(directory/'hermite95formal.json')
    assert h['mode']=='formal' and h['reference']==sig and h['held_out']==[52196,52388]
    assert h['count']==192 and len(x)==288
    assert h['locked']['alpha']==h['stats']['alpha']
    z=np.array(h['measure'])
    assert z.shape==(192,ROOM)
    np.testing.assert_allclose(old(z),x[96:],rtol=1.e-11,atol=1.e-8)
    out=dict(version=1,reference=sig,move=moved,hermite=hsh,limits=limits,full=compare(x,move),
             test=compare(z,move[96:],h['locked']['alpha']))
    body=(json.dumps(out,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    return body


if __name__=='__main__':
    directory=Path(sys.argv[1])
    result=review(directory,sys.argv[2])
    if result is not None:
        target=directory/'uniformReview94.json'
        if target.exists():
            assert target.read_bytes()==result
        else:
            with target.open('xb') as f:
                f.write(result)
        print('REVIEW',sha256(result).hexdigest())
        for k in ('full','test'):
            y=json.loads(result)[k]
            print(k,y['family'],y['critical'])
            for metric,rows in y['scales'].items():
                print(metric,' '.join(f"{n} {v['value']*100:+.3f}%" for n,v in rows.items()))
