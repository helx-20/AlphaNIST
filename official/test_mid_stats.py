"""Check the midpoint, independent variable-slot bootstrap, including common ties."""
from mid_stats import *
from mid_source import key,parse
from mid_scale import label as scaled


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
    assert scaled('midh114')=='u114midh114'
    for n in ('u114midw112','u114midr117','b112bendr113','b116stepwise113','u114midr113x'):
        reject(lambda:parse(n))
    r=np.random.default_rng(121)
    slots=np.tile([1,3,3,7,10,10,10,19],(5,5,1))
    y=r.integers(3,size=(*slots.shape,4,3),dtype=np.int8)
    a=analyze(y,slots,200)
    assert a['slots']==125 and a['family']==42
    rates=np.stack([(y==code).mean((0,1,2))*100. for code in range(3)])
    bp=direct(y,slots)
    assert np.allclose(bp.sum(1),100.)
    items={}
    values=np.concatenate([rates[None],bp])
    # Encode the seven contrasts independently of the implementation.
    mat=np.array([[-1,1,0,0],[-1,0,1,0],[-1,0,0,1],[0,-1,1,0],[0,-1,0,1],
                  [0,0,-1,1],[0,-.5,-.5,1.]])
    for i,tag in enumerate(('W_R','M_R','H_R','M_W','H_W','H_M','H_WM')):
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
    assert same['critical'] is None and not same['better'] and not same['centered']
    assert all(v['joint'] is None and v['direction']=='undefined' for v in same['items'].values())
    y[...,:3,:]=1
    y[:,:,0,:3,:]=0
    won=analyze(y,slots,200)
    assert won['better'] and not won['centered']
    y[...,2,:]=0
    half=analyze(y,slots,200)
    assert not half['better'] and half['centered']
    assert half['items']['H_WM_success_full']['direction']=='positive'
    y[0,0,0,0,0]=3
    reject(lambda:analyze(y,slots,200))
    print('42 endpoints, separate bootstrap, ties, high midpoint yet tied endpoint OK')


if __name__=='__main__':
    check()
