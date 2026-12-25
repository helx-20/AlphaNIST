"""Paired, within-period replay of declared fork rankings with a fixed first segment."""
from pathlib import Path
import sys,json
import numpy as np
from fork_age_rank import batches,fit,replay,movements,calibration,PRICE
from fork_age_source import sha,SOURCES,CACHE

PINS={'72':'7cbd71ec7e27c0d8d352894914f90b5071b7a9bd66f3bf5aa6dadd609cf14f72','80':'7b9efb672bf33244d63c0e661b47eb97fb4e7cd0bd8ef1fa3d17c10991c1b980','Random':'1c030ab4a18e6556b309fed53a9fdfaea8bf7d1c290ff59a4c32766664989b02'}
SEED=76251242
PAIR=((2,0),(2,1),(1,0),(5,3),(5,4),(4,3))
TAGS=('age-base','age-pool','pool-base')
SCALES=('raw','adam')


def evaluate(a):
    assert a.ndim==2 and a.shape[1]==23 and np.isfinite(a).all()
    assert a[:,:5].min()>0
    c=a[:,1,None]/a[:,0,None]
    v=a[:,2:4]/a[:,:1]
    f=a[:,5:].reshape(len(a),6,3)/a[:,4,None,None]
    j=(c[:,None,:]+f[:,:,:1])*(v[:,None,:]-f[:,:,1:])
    ref=c*v
    assert (j>0).all() and (f[:,:,0]>=0).all()
    delta=np.stack([(j[:,l]-j[:,r])/ref for l,r in PAIR],axis=1)
    np.testing.assert_allclose(delta[:,0],delta[:,1]+delta[:,2],rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(delta[:,3],delta[:,4]+delta[:,5],rtol=0.,atol=1.e-12)
    return j/ref[:,None,:]-1.,delta


def resample(a,rng):
    assert a.shape==(192,23)
    v=np.zeros((10000,23))
    for x in np.split(a,2):
        v+=rng.multinomial(96,np.full(96,1/96.),size=10000)@x
    return evaluate(np.vstack((a.sum(0),v)))[1]


def report(data):
    assert tuple(data)==('72','80')
    rng=np.random.default_rng(SEED)
    x=np.stack([resample(np.array(r['measure']),rng) for r in data.values()],1)
    assert x.shape==(10001,2,6,2) and np.isfinite(x).all()
    delta=x[0]
    se=x[1:].std(0,ddof=1)
    valid=se>1.e-14
    assert valid.any()
    std=(x[1:,valid]-x[0,valid])/se[valid]
    critical=float(np.quantile(np.abs(std).max(1),.95))
    assert np.isfinite(critical) and critical>0.
    results={}
    for i,name in enumerate(data):
        table={}
        for j,area in enumerate(('common','four')):
            checks=[]
            for k,tag in enumerate(TAGS):
                row={}
                for h,metric in enumerate(SCALES):
                    idx=i,j*3+k,h
                    p,s=map(float,(delta[idx],se[idx]))
                    row[metric]=dict(value=p,se=s,joint=[p-s*critical,p+s*critical] if valid[idx] else None)
                table[area+'_'+tag]=row
                r,a=row['raw']['joint'],row['adam']['joint']
                checks.append(r is not None and a is not None and r[1]<0 and a[0]<=0)
            if j==0:
                passed=all(checks[:2])
        results[name]=dict(rows=table,passed=passed)
    return dict(draws=10000,seed=SEED,critical=critical,family=24,defined=int(valid.sum()),results=results)


def matrix(x):
    assert x.shape==(512,24,9)
    assert (x[:,0,:5,None].transpose(0,2,1)==x[:,:,:5]).all()
    assert (x[::2,0,2]==0).all() and (x[1::2,0,2]==1).all()
    assert (x[::2,0,:2]==x[1::2,0,:2]).all()
    pos=x.reshape(-1,9)
    assert set(pos[:,0].astype(int))=={12,14,18}
    assert (pos[:,4]>=24).all()
    return pos[:,[3,5,6,7,8]]


def read(work,label):
    fp=work/f'agePrivate{label}.npz'
    assert sha(fp)==PINS[label]
    with np.load(fp,allow_pickle=False) as f:
        tag=CACHE if label=='Random' else SOURCES[int(label)][1]
        assert f['source'].item()==tag
        return dict(f)


def analyze(tape,epoch):
    assert epoch in (72,80) and tape['v'].shape==(288,17)
    source=tape['v']
    base=3 if epoch==72 else 1
    cards=batches(tape)
    train=[next(cards) for _ in range(192)]
    study=fit(train)
    beta=np.asarray(study['coeff'])[:,-2:]
    for card,row in enumerate(train):
        flags,ids,age,val=replay(row,beta)
        if card%2==0:
            old=val[0]
        else:
            np.testing.assert_allclose(old+val[0],source[card//2,5+3*base:8+3*base],rtol=2.e-11,atol=1.e-9)
    del train
    panel=[]
    moves=[]
    actual=[]
    rank=[]
    thresholds=[]
    for i,frames in enumerate(cards):
        choice=replay(frames,beta)
        mark,ids,age,value=choice
        assert np.array_equal(value[0],value[3])
        actual.append([int(z.sum()) for z in mark])
        moves.append([movements(choice,l,r) for l,r in PAIR])
        for f in frames:
            if f.t<352:
                continue
            ix=f.ranked()
            line=f.v[ix[-1],6] if len(ix)==f.k and f.k else 0.
            thresholds.append([f.k,len(ix),line])
            tail=f.v[ix[f.k//2:]][:,[1,4,5,8,7]]
            rank.append(tail)
        if i%2==0:
            prior=value
        else:
            s=source[96+i//2]
            full=prior+value
            np.testing.assert_allclose(full[0],s[5+3*base:8+3*base],rtol=2.e-11,atol=1.e-9)
            panel.append(np.r_[s[:5],full.ravel()])
    assert len(panel)==192 and len(actual)==384 and len(rank)==3072
    x=np.array(panel)
    summed=x.sum(0,keepdims=True)
    full,_=evaluate(summed)
    thresholds=np.array(thresholds)
    active=thresholds[:,0]>0
    short=thresholds[:,1]<thresholds[:,0]
    moves=np.sum(moves,0)
    actual=np.sum(actual,0)
    for j,(l,r) in enumerate(PAIR):
        m=moves[j]
        assert sum(m[:4])==actual[l] and sum(m[:3])+m[-1]==actual[r]
    y=np.concatenate(rank)
    residual=calibration(y,study['bounds'])
    return dict(study=study,count=actual.tolist(),moves=moves.tolist(),ref=int(summed[0,0]),
                birth=int(summed[0,4]),q=np.quantile(thresholds[active,2],[0,.25,.5,.75,1]).tolist(),
                empty=int((~active).sum()),short=int(short.sum()),
                n_edge=len(y),bins=residual.tolist(),measure=x.tolist(),whole=full[0].tolist())


def run(work):
    reports={}
    for t in ('72','80'):
        reports[t]=analyze(read(work,t),int(t))
    y=matrix(read(work,'Random')['x'])
    bins=calibration(y,reports['72']['study']['bounds'],True)
    assert bins[:,:,0].sum()==12288
    return dict(caches=PINS,source={str(t):s for t,(f,s) in SOURCES.items()},price=PRICE,private_source=CACHE,
                cut=[32,64],endpoints=reports,random=bins.tolist(),stats=report(reports))


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=1))
