"""Check every source/terminal assignment by a streaming reference, plus pairs by enumeration."""
import numpy as np
from history_fit import halves,label,choices,describe

rnd=np.random.default_rng(103092)
def run():
    for cut in (1,3,15,124):
        for width in (1,6,21):
            n=17
            slots=rnd.integers(n,size=width)
            roots=np.arange(width)
            resets=list(zip(roots,slots))
            errors=[]
            gold=np.zeros((2,n,3),np.int64)
            for i in range(2*cut):
                for k in range(width):
                    if i not in [cut-1,cut] and rnd.random()>.33:
                        continue
                    hit=(i>=cut)*1
                    fail=rnd.integers(2)
                    gold[hit,slots[k]]+=[1,fail,fail]
                    if fail:
                        errors.append((i*width+k,roots[k],slots[k],1,1,1,1))
                    roots[k]=(i+1)*width+k
                    slots[k]=rnd.integers(n)
                    resets.append((roots[k],slots[k]))
            src=np.asarray(resets)
            err=np.asarray(errors,dtype=np.float64).reshape(-1,7)
            assert np.array_equal(halves(src,err,width,n,cut),gold)
            if len(err):
                for j in (0,1,2):
                    bad=err.copy()
                    bad[0,j]+=1
                    try:
                        halves(src,bad,width,n,cut)
                    except AssertionError:
                        continue
                    raise ValueError('accepted shifted terminal',j)
    a=np.array([[[1,0,0],[1,1,1],[1,0,0],[10,1,0],[0,0,0]],
                [[1,1,0],[0,0,0],[3,1,0],[10,8,4],[0,0,0]]])
    l=label(a)
    for j in range(a.shape[1]):
        obs=[(h,int(v<f)) for h,(n,f,s) in enumerate(a[:,j,:]) for v in range(n)]
        for key in ('all','same','cross'):
            vals=[u*(1-v) for m,(i,u) in enumerate(obs) for b,(j2,v) in enumerate(obs)
                  if m!=b and (key=='all' or (i==j2)==(key=='same'))]
            assert (l[key][0][j],l[key][1][j])==(sum(vals),len(vals))
    assert l['same'][1][0]==0 and l['cross'][1][0]==2
    t=np.repeat(np.arange(5),5)
    hits={age:rnd.integers(2,10,(len(t),3)) for age in (80,84,88,92,96)}
    for k,v in hits.items():
        v[:,0]=10
        v[:,2]=1
    laws,dates=choices(t,100,hits)
    assert dates==dict(frozen=[80,84],recent=[92,96],cumulative=[80,84,88,92,96])
    for k in laws:
        assert np.all(laws[k]>=1)
    d=describe(t==0,{k:(np.tile(x,5),np.tile(y,5)) for k,(x,y) in l.items()},laws)
    for name,r in d['measures'].items():
        valid=l[name][1]>0
        for key,v in r['by'].items():
            mass=laws[key][:5]/laws[key][:5].sum()
            b=laws['frozen'][:5]/10
            values=l[name][0]/np.maximum(l[name][1],1)
            U=.5 if name in ('all','same','cross') else 1.
            expand=[]
            for case in range(2**int((~valid).sum())):
                values[~valid]=[U*((case>>j)%2) for j in range(int((~valid).sum()))]
                expand.append(((mass-b)*values).sum())
            np.testing.assert_allclose(v['range_missing'],[min(expand),max(expand)],atol=1.e-14)
    print('HISTORY_FIT_OK')

if __name__=='__main__':
    run()
