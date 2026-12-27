"""Constrained finite-policy learning. Fit on select only; no test or holdout input."""
from pathlib import Path
import os,json,sys
import numpy as np
from sensitivity_read import receipt,digest
from matrix_data import INDEX,PLAN,ACT,BUNDLE,groups,directory

LAM=(.005,.02,.08,.32,None)
FILE='matrixChoice92.json'
FOLDS=4
TASKS=('large_gear','square16','square12','round8','RJ45')
POLICIES=('zero','two','three','b2','b3')


def log_ratio(x,s,a):
    assert a.shape==(8,8) and x.shape==s.shape and x.ndim==2 and x.shape[1]==64
    return x@a.ravel()-.5*(s@(a.T@a).ravel())


def project(a,radius):
    u,d,vt=np.linalg.svd(a,full_matrices=False)
    if d[0]<=radius:
        return a.copy()
    return (u*np.minimum(d,radius))@vt


def value(x,s,w,a,target,lam):
    r=w*np.exp(log_ratio(x,s,a))
    diff=a-target
    f=float(r.sum()+lam*(diff*diff).sum()/16.)
    # The stale policy scores eps are fixed by the original single trajectory.
    grad=(r@x).reshape(8,8)-a@(r@s).reshape(8,8)+lam*diff/8.
    assert np.isfinite(f) and np.isfinite(grad).all()
    return f,grad


def optimize(x,s,w,radius,lam):
    a=target=radius*np.eye(8)
    assert radius in (2,3) and (w>0).all() and len(w)>0
    if lam is None:
        return target,dict(status='fixed',updates=0)
    w=w/w.sum()
    y,g=value(x,s,w,a,target,lam)
    start=y
    status='limit'
    n=0
    least=None
    for _ in range(80):
        alpha=16.
        for _ in range(32):
            b=project(a-alpha*g,radius)
            step=np.linalg.norm(a-b)
            if step<1.e-8:
                status='step'
                break
            z,h=value(x,s,w,b,target,lam)
            if y-z>=.1*step**2/alpha:
                a,y,g=b,z,h
                least=alpha if least is None else min(least,alpha)
                n+=1
                break
            alpha*=.5
        else:
            status='rejected'
        if status!='limit':
            break
    assert y<=start and np.linalg.norm(a,2)<=radius+1.e-12
    return a,dict(start=start,final=y,updates=n,smallest=least,status=status)


def sample():
    parts=[]
    for j,(rec,z) in enumerate(groups('select')):
        keep=z['y']>0
        x,s=[z[k][keep].reshape(-1,64) for k in ('x','s')]
        parts.append((x,s,z['w'][keep],z['task'][keep],np.full(len(x),j//32)))
    x,s,w,t,f=[np.concatenate(v) for v in zip(*parts,strict=True)]
    assert len(parts)==128 and len(w)==14606
    assert x.dtype==s.dtype==w.dtype==np.float64
    assert set(t)==set(range(5)) and set(f)==set(range(FOLDS))
    return x,s,w,t,f


def select(x,s,w,t,f,radius):
    rows=[]
    for lam in LAM:
        folds=[]
        for j in range(FOLDS):
            values=[]
            for k in range(5):
                train=(t==k)&(f!=j)
                test=(t==k)&(f==j)
                assert train.any() and test.any()
                a,r=optimize(x[train],s[train],w[train],radius,lam)
                score=float(w[test]@np.exp(log_ratio(x[test],s[test],a)))
                values.append(dict(task=k,train=int(train.sum()),test=int(test.sum()),loss=score,fit=r))
            folds.append(values)
        rows.append(dict(lam=lam,loss=sum(v['loss'] for fold in folds for v in fold),folds=folds))
    i=min(range(len(rows)),key=lambda q:(rows[q]['loss'],-q))
    lam=LAM[i]
    final=[]
    for k in range(5):
        mask=t==k
        a,r=optimize(x[mask],s[mask],w[mask],radius,lam)
        final.append(dict(task=k,n=int(mask.sum()),matrix=a.tolist(),fit=r,
                          singular=np.linalg.svd(a,compute_uv=False).tolist()))
    return dict(radius=radius,cv=rows,chosen=i,lam=lam,models=final)


def matrices(d):
    assert d['index']==INDEX['select'] and d['protocol']==PLAN and d['head']==BUNDLE and d['actor']==ACT
    assert tuple(d['tasks'])==TASKS and tuple(d['rules'])==('b2','b3')
    identity=np.tile(np.eye(8),(5,1,1))
    out={'zero':identity*0.,'two':identity*2.,'three':identity*3.}
    for tag,radius in [('b2',2),('b3',3)]:
        a=d['rules'][tag]
        assert a['radius']==radius and tuple(v['lam'] for v in a['cv'])==LAM
        assert [q['task'] for q in a['models']]==list(range(5))
        for v in a['cv']:
            assert len(v['folds'])==FOLDS
            assert sum(u['loss'] for h in v['folds'] for u in h)==v['loss']
            assert sum(u['test'] for h in v['folds'] for u in h)==d['failed']
            for h in v['folds']:
                assert [u['task'] for u in h]==list(range(5))
                assert all(u['train']+u['test']==b['n'] for u,b in zip(h,a['models'],strict=True))
        i=min(range(len(LAM)),key=lambda j:(a['cv'][j]['loss'],-j))
        assert i==a['chosen'] and LAM[i]==a['lam']
        array=np.array([v['matrix'] for v in a['models']])
        assert array.shape==(5,8,8) and np.isfinite(array).all()
        norms=np.linalg.svd(array,compute_uv=False)
        assert norms.max()<=radius+1.e-12
        np.testing.assert_allclose(norms,[v['singular'] for v in a['models']],atol=1.e-12,rtol=0.)
        if LAM[i] is None:
            np.testing.assert_array_equal(array,identity*radius)
        out[tag]=array
    return out


def main():
    x,s,w,t,f=sample()
    doc=dict(protocol=PLAN,actor=ACT,head=BUNDLE,index=INDEX['select'],tasks=TASKS,failed=len(w),n=524288,
             cards=digest(directory('select')/'summary.json'),operator=digest(Path(__file__)),
             data=digest(Path(__file__).with_name('matrix_data.py')),rules={})
    for tag,radius in [('b2',2),('b3',3)]:
        model=select(x,s,w,t,f,radius)
        doc['rules'][tag]=model
        print(tag,model['lam'],[round(v['loss'],3) for v in model['cv']],flush=True)
    matrices(doc)
    print('MATRIX_FIT',receipt(Path(FILE),doc),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    assert len(sys.argv)==1
    main()
