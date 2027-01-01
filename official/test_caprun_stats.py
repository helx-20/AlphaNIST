"""Check the two caps, independent variable-slot bootstrap, including common ties."""
from caprun_stats import *
from caprun_source import key,parse
from caprun_scale import label as scaled


def reject(fn):
    try:fn()
    except (AssertionError,ValueError):return
    raise AssertionError('accepted')


def direct(y,slots):
    rng=np.random.default_rng(SEED)
    f=np.zeros((200,3,4,3))
    for bank,g in zip(y,slots):
        for task,v in zip(bank,g):
            ids=np.unique(v)
            pick=rng.choice(ids,size=(200,len(ids)))
            for i,s in enumerate(pick):
                rows=np.concatenate([task[v==j] for j in s])
                for c in range(3):
                    f[i,c]+=(rows==c).mean(0)*4
    return f


def check():
    for age in AGES:
        for m in ARMS:
            assert parse(key(112,m,age))==(112,m,age)
    assert scaled('caphigh114')=='j114caphigh114'
    assert scaled('bendw114')=='b116bendw114'
    for n in ('j114caplow112','j114caphigh117','b116bendr115','b112bendr113','b116stepwise113','j114caplow113x','j114bendw114'):
        reject(lambda:parse(n))
    r=np.random.default_rng(121)
    slots=np.tile([1,3,3,7,10,10,10,19],(5,5,1))
    y=r.integers(3,size=(*slots.shape,4,3),dtype=np.int8)
    a=analyze(y,slots,200)
    assert a['slots']==125 and a['family']==30
    rates=np.stack([(y==code).mean((0,1,2))*100. for code in range(3)])
    bp=direct(y,slots)
    assert np.allclose(bp.sum(1),100.)
    items={}
    values=np.concatenate([rates[None],bp])
    # Encode the five contrasts independently of the implementation.
    mat=np.array([[-1,0,1,0],[-1,0,0,1],[0,-1,1,0],[0,-1,0,1],
                  [0,0,-1,1]])
    for i,tag in enumerate(('L_R','U_R','L_W','U_W','U_L')):
        for j,measure in enumerate(('success','safety','timeout')):
            v=mat[i]@values[:,j]*(1 if not j else -1)
            items[tag+'_'+measure+'_full']=v@np.array([.5,.5,0.])
            if j==0:
                for c,point in enumerate(['113','114','six']):
                    items[tag+'_'+measure+'_'+point]=v[:,c]
    m=np.stack(list(items.values()),axis=1)
    dev=m[1:].std(0,ddof=1)
    assert dev.min()>0
    q=np.quantile(np.max(np.abs((m[1:]-m[0])/dev),axis=1),.95)
    assert abs(a['critical']-q)<1.e-11
    for j,(k,z) in enumerate(items.items()):
        row=a['items'][k]
        np.testing.assert_allclose([row['pp'],row['se'],*row['joint']],
           [z[0],dev[j],z[0]-q*dev[j],z[0]+q*dev[j]],atol=1.e-11,rtol=0)
    y[:]=0
    same=analyze(y,slots,200)
    assert same['critical'] is None and not same['upper'] and not same['lower']
    assert all(v['joint'] is None and v['direction']=='undefined' for v in same['items'].values())
    y[...,:3,:]=1
    y[:,:,0,:3,:]=0
    won=analyze(y,slots,200)
    assert won['upper'] and not won['lower']
    y[...,2,:]=0
    half=analyze(y,slots,200)
    assert half['upper'] and half['lower']
    assert half['items']['U_L_success_full']['direction']=='undefined'
    y[0,0,0,0,0]=3
    reject(lambda:analyze(y,slots,200))
    print('30 endpoints, separate bootstrap, ties, tied upper and lower OK')


if __name__=='__main__':
    check()
