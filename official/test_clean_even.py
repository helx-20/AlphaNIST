"""Compare joint estimates to direct resampling of all repetitions at each selected slot."""
from clean_even import *

rng=np.random.default_rng(1957)
a=np.tile(np.array([0,0,1,2,2,2,3]),(5,5,1))
x=rng.integers(0,4,size=(*a.shape,7))
x[...,5]=x[...,0]
z=summarize(x,a,300)
assert z['family']==9 and z['items']['even_start_first']['direction']=='undefined'
r=np.random.default_rng(SEED)
d=np.zeros((300,7))
for ix in range(5):
    for j in range(5):
        for q in range(300):
            y=np.concatenate([x[ix,j][a[ix,j]==k] for k in r.integers(0,4,size=4)])
            d[q]+=(y==0).mean(0)*4.
def make(v):
    y=v[...,5:7]
    return np.concatenate([np.column_stack((w,w.mean(1))) for w in (y-v[...,0:1],y-v[...,1:3],y-v[...,3:5])],axis=-1)
p=make(((x==0).mean((0,1,2))*100)[None,:])[0]
s=make(d)
std=s.std(0,ddof=1)
ok=std>1e-11
crit=np.quantile((abs(s[:,ok]-p[ok])/std[ok]).max(1),.95)
assert abs(crit-z['critical'])<1e-10
for j,m in enumerate(z['items'].values()):
    assert abs(m['pp']-p[j])<1.e-10 and abs(m['se']-std[j])<1.e-10
    if ok[j]:assert np.allclose(m['joint'],p[j]+np.array([-1,1])*crit*std[j])
print('nine simultaneous intervals verified')

from copy import deepcopy

def sample(age):
    def receipt(k):
        return dict(code=EVEN,run='CleanRowsgduGrowplainS96U2000',method='rows',parent=ORIGINAL,
            score='-',bank=BANK,screen=CERT,sha_launch='a'*64,updates=k,steps=k*524288,
            checkpoint=dict(sha=('b' if k==1000 else 'c')*64,iteration=113000+k,
                            adam=20*(113001+k),tail=352 if k==1000 else 206,lr=1.e-5),
            streams={str(j):dict(last_lr=1.e-5) for j in range(96,100)})
    part,final=receipt(age-113000),receipt(2000)
    part['leg']=2000
    final['seeds']={str(j):dict(mask_hits=0) for j in range(96,100)}
    final['conditional']=dict(ranks=4,rollout_rows=524288,batch_rows=65536,
        uses=[0,524288000,524288000]+[0]*17,updates=2000,error_max=1.e-7,upper=[1.,.5,.3,0.,.02])
    return dict(manifest=EVEN,receipt=part,final=final)

bad=0
for age in (114000,115000):
    a=sample(age)
    assert even_check('weven',age,a)==a['receipt']['checkpoint']['sha']
    for key in ['manifest','receipt.leg','receipt.sha_launch','final.seeds.98.mask_hits',
                'receipt.checkpoint.tail','final.checkpoint.tail','final.method','final.bank',
                'final.conditional.uses','final.conditional.ranks','final.conditional.rollout_rows',
                'final.conditional.error_max','receipt.code','final.score','final.steps',
                'final.conditional.batch_rows','receipt.streams.97.last_lr','receipt.updates',
                'receipt.checkpoint.iteration','final.parent','final.seeds','final.checkpoint.adam']:
        copy=deepcopy(a)
        p=copy
        for k in key.split('.')[:-1]:
            p=p[k]
        p[key.split('.')[-1]]=99 if key.endswith('error_max') else -8
        try:
            even_check('weven',age,copy)
        except (AssertionError,TypeError,KeyError):
            bad+=1
        else:
            raise AssertionError(key)
assert bad==44
print('44 receipt mutations rejected')
