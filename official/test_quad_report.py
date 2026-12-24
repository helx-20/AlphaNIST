"""Independent two-arm resampling and rejection checks. No simulator required."""
import numpy as np
from quad_report import analyze,ARMS,AGES,check_sources,label,STAT
from rank_sensitivity import draw_by_task
from quad_source import parse,device

def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError('invalid case accepted')


rng=np.random.default_rng(1243)
slots=np.repeat(np.arange(425).reshape(5,5,17),np.arange(17)%3+1,axis=2)
y=rng.random((*slots.shape,2,4)) < np.array([[.6,.5,.4,.3],[.5,.5,.5,.6]])
r=analyze(y,slots,300)
assert r['family']==7
raw=draw_by_task(y.reshape(*slots.shape,8).astype(np.int8),slots,300).mean(0)
v=100*y.mean((0,1,2))
def by_hand(x):
    a,b,c,d=x.T
    return np.stack([a,b,c,d,(a+b+c+d)/4,(a+2*b+3*c+4*d)/30,(d+c-b-a)/2],axis=-1)
u=by_hand(v[1]-v[0])
boot=by_hand(raw[:,4:]-raw[:,:4])
se=boot.std(0,ddof=1)
q=np.percentile(np.max(abs((boot-u)/se),axis=1),95)
for j,k in enumerate(STAT):
    x=r['stats'][k]
    np.testing.assert_allclose(x['pp'],u[j],atol=1.e-12)
    np.testing.assert_allclose(x['joint'],u[j]+np.array([-1,1])*se[j]*q,atol=1.e-12)
    np.testing.assert_allclose(x['single'],np.percentile(boot[:,j],[2.5,97.5]),atol=1.e-12)
assert r['positive_all']==bool(np.all((u-q*se)[4:]>0))
reject(analyze,y[...,:3],slots,300)
reject(analyze,np.zeros_like(y),slots,300)
d={}
for a in AGES:
    for m in ARMS:
        k=label(m,a)
        age=(a-72)*1000
        n=2 if m=='plain' else 4
        d[k]=dict(age=a*1000,entropy_on=age,entropy_off=0,parent='parent',receipt='base',sha=k,
                  first=list(range(n)),initial=list(range(n)),actions=list(range(n)),pilot=m,
                  changes=[dict(at=at) for at in (64000,128000) if at<=age*32],
                  quad=dict(ranks=n,steps=age*524288,updates=age))
        if m=='quad':
            assert parse(k)==(72,m,a) and device(k,8741)==0
check_sources(d,ARMS,AGES)
reject(parse,'n76quad72')
reject(parse,'n76price76')
reject(parse,'n76quad77')
for k,v in [('initial',[1,0,2,3]),('first',[0,1]),('entropy_off',1),('receipt','x'),('actions',[0,1,3,2])]:
    w=d[label('quad',75)]
    old=w[k]
    w[k]=v
    reject(check_sources,d,ARMS,AGES)
    w[k]=old
print('independent eight-column draw, seven contrasts and four-worker source invariants passed')
