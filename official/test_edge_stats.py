"""Check the live A receipt and an independent variable-slot bootstrap, including common ties."""
from edge_stats import *
from edge_source import key,parse
from edge_scale import label as scaled


def reject(fn):
    try:fn()
    except (AssertionError,ValueError):return
    raise AssertionError('accepted')


def direct(y,slots):
    rng=np.random.default_rng(SEED)
    f=np.zeros((200,3,3,5))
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
        for m in ('wideback','oneback'):
            assert parse(key(112,m,age))==(112,m,age)
    assert scaled('wideback116')=='h116wideback116'
    for n in ('h116wideback112','h116oneback117','h112oneback113','h116stepwise113','h116oneback113x'):
        reject(lambda:parse(n))
    d=json.loads((HERE/'roadPoint116.json').read_bytes())
    bill=closure({},'stepwise',116,d)
    assert bill['failed']==851635 and bill['completed']==19868670
    assert sum(map(sum,bill['outcomes']))==3649387 and bill['levels']==(2,4,8)
    d['training'][label('stepwise',116)]['training'][0][0]+=1
    reject(lambda:closure({},'stepwise',116,d))
    r=np.random.default_rng(121)
    slots=np.tile([1,3,3,7,10,10,10,19],(5,5,1))
    y=r.integers(3,size=(*slots.shape,3,5),dtype=np.int8)
    a=analyze(y,slots,200)
    assert a['slots']==125 and a['family']==45
    rates=np.stack([(y==code).mean((0,1,2))*100. for code in range(3)])
    bp=direct(y,slots)
    assert np.allclose(bp.sum(1),100.)
    items={}
    for term,name in enumerate(TERMS):
        for l,h in PAIRS:
            x,b=CODES.index(l),CODES.index(h)
            sign=1 if term==0 else -1
            values=np.concatenate([rates[None],bp])[:,term]
            v=sign*(values[:,x]-values[:,b])
            for win,weights in zip(WINDOWS,([.5,.5,0,0,0],[0,0,.5,.5,0],[.25]*4+[0],[-.5,-.5,.5,.5,0],[0]*4+[1])):
                items['_'.join((l,h,name,win))]=v@np.array(weights)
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
    assert same['critical'] is None and not any(same['better'].values()) and not any(same['sustained'].values())
    assert all(v['joint'] is None and v['direction']=='undefined' for v in same['items'].values())
    y[...,1:,:]=1
    y[:,:,0,1:,:]=0
    won=analyze(y,slots,200)
    assert won['better']==won['sustained']==dict(L_A=True,L_N=True,N_A=False)
    y[:,:,:,0,2:4]=y[:,:,:,1,2:4]
    half=analyze(y,slots,200)
    assert half['better']==won['better'] and not any(half['sustained'].values())
    y[0,0,0,0,0]=3
    reject(lambda:analyze(y,slots,200))
    print('A receipt, 45 endpoints, common bootstrap, ties, gate and timing checks OK')


if __name__=='__main__':
    check()
