"""Direct per-original comparisons, plus a denominator and batch-bootstrap cross-check."""
import numpy as np
from sensitivity_select import slopes
from sensitivity_eval import STAGES,RULES,account,choose,draw
from sensitivity_stats import calculate,joint,vector,decision,draw_rows,PARTS,KEYS


def scalar(length,phase,orders,action,original,k,rule):
    start=np.cumsum(length)-length
    result=[];seen=set()
    for tick,order in zip(STAGES,orders,strict=True):
        q=[]
        for i in order:
            t=tick+phase[i]
            if i in seen or t>=length[i] or t>128:
                continue
            index=start[i]+t
            key={'action':action[index],'risk':original[index],'random':0.}[rule]
            q.append((i,t,key))
        for i,t,score in sorted(q,key=lambda item:-item[2])[:k]:
            assert i not in seen
            result.append((i,t))
            seen.add(i)
    return result


def check():
    rng=np.random.default_rng(882)
    logs=np.array([[[2.,1.],[-1.,1.],[1.,1.],[6.,2.],[0.,0.],[6.,2.]],
                   [[-1.,8.],[2.,8.],[0.,4.],[0.,0.],[0.,0.],[0.,0.]]])
    choice=slopes(logs)
    assert choice['chosen']==3 and choice['name']=='one44'
    assert choice['scales']==[1./9,1./9,.2,2.,0.,2.]
    assert slopes(np.zeros_like(logs))['name']=='outcome8'
    rows=[]
    for j in range(25):
        n=80
        length=rng.integers(1,351,n)
        length[:10]=[1,8,9,15,16,23,24,128,129,136]
        if j==0:
            length[:]=350
        if j==1:
            length[:]=5
        if j==2:
            length[:]=16
        f=rng.integers(0,2,n).astype(float)
        w=.1+rng.random(n)
        task=rng.integers(0,5,n)
        a,p,h,b=rng.random((4,length.sum()))
        b=b.round(1)
        a=a.round(1)
        h=h-.5
        seed=131+j
        phase,orders=draw(n,seed)
        assert np.array_equal(np.bincount(phase),np.full(8,10))
        act=choose(length,phase,orders,b,a*(1.-a),3)
        data=account(length,f,w,task,a,p,h,b,seed,3)
        assert 'raw' not in data and isinstance(data['raw_loss'],float)
        start=np.cumsum(length)-length
        for rule in RULES:
            z=scalar(length,phase,orders,b,a*(1.-a),3,rule)
            assert z==list(zip(*act[rule],strict=True))
            result=np.zeros(6)
            for i,t in z:
                first=start[i]+t
                s=slice(first,start[i]+min(t+8,length[i]))
                direct=(p[first]-f[i])**2-(p[first]-f[i]-h[s].sum())**2
                g=((p[s]-f[i])**2-(p[s]-f[i]-h[s])**2).sum()
                result+=np.array([1,length[i]-t,direct,g,min(8,length[i]-t),b[first]])
            np.testing.assert_allclose(result,[data[rule][u] for u in ('n','length','direct','gain','windows','forecast')],atol=1.e-11)
        g=np.array([((p[t:t+v]-y)**2-(p[t:t+v]-y-h[t:t+v])**2).sum() for t,v,y in zip(start,length,f,strict=True)])
        np.testing.assert_allclose([data['g'],data['wg']],[g.sum(),w@g])
        if j>2:
            u=calculate(vector(data)[None,:])[0]
            assert np.isclose(u[0],g.mean()/np.var(f))
            reference=w@g/np.sum(w*(f-np.average(f,weights=w))**2)
            assert np.isclose(u[2],reference)
            rows.append(vector(data))
    mat=np.stack(rows)
    matrices={part:mat[k::2] for k,part in enumerate(PARTS)}
    rng=np.random.default_rng(111)
    draws=[]
    expected=[]
    for part,x in matrices.items():
        ids=rng.integers(len(x),size=(200,len(x)))
        draws.append(calculate(x[ids].sum(1)))
        expected.extend(calculate(x.sum(0,keepdims=True))[0])
    test=joint(matrices,200,111)
    allboot=np.column_stack(draws)
    sd=allboot.std(0,ddof=1)
    crit=np.quantile((np.abs(allboot-np.array(expected))/sd).max(1),.95)
    assert abs(test['critical']-crit)<1.e-10
    for j,part in enumerate(PARTS):
        for i,key in enumerate(KEYS):
            loc=j*12+i
            rec=test['parts'][part][key]
            np.testing.assert_allclose([rec['estimate'],rec['se'],rec['lo'],rec['hi']],
                                       [expected[loc],sd[loc],expected[loc]-sd[loc]*crit,expected[loc]+sd[loc]*crit])
    z=matrices['hold'][0:1]
    flat={part:np.repeat(z,2,axis=0) for part in PARTS}
    flat_test=joint(flat,50)
    assert flat_test['valid']==0 and not any(decision(flat_test).values())
    for part in PARTS:
        for key in ('per_pick','vs_risk','rate_vs_risk','information'):
            test['parts'][part][key]['lo']=1.
    assert all(decision(test).values())
    test['parts']['check']['rate_vs_risk']['lo']=0.
    assert decision(test)==dict(replicated=True,advance=False)
    print('PASS six candidates, zero denominator, phase boundary, retirement, ties, windows, direct gain, 24 simultaneous intervals')


if __name__=='__main__':
    check()
