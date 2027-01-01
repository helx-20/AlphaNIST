"""Check paired estimands against direct same-slot draws with unequal multiplicities."""
import numpy as np
from clean_series import aggregate,cell,index,pair,PAIRS,LABELS,CUTS


def test():
    g=np.random.default_rng(157)
    segments=[]
    for n,hi in [(15,4),(10,6),(23,7)]:
        ids=np.arange(n)%hi
        x=g.integers(0,2,(n,2,4))
        segments.append((ids,x))
    reps,seed=258,1307
    a=aggregate(segments,reps,seed)
    rng=np.random.default_rng(seed)
    sims=np.zeros((reps,2,4))
    pt=np.zeros((2,4))
    for ix,x in segments:
        pt+=x.mean(0)
        nr=ix.max()+1
        for j,draw in enumerate(rng.integers(0,nr,size=(reps,nr))):
            sample=np.concatenate([x[ix==slot] for slot in draw])
            sims[j]+=sample.mean(0)
    diffs=[]
    cnt=0
    for r,l in PAIRS:
        u,v=(pt[:,r]-pt[:,l])*100/len(segments)
        s,b=(sims[:,:,r]-sims[:,:,l]).T*100/len(segments)
        for at,w,z in zip(CUTS,[u,v,(u+v)/2,v-u],[s,b,(s+b)/2,b-s],strict=True):
            x=a['items'][f'{LABELS[r]}_{LABELS[l]}_{at}']
            std=z.std(ddof=1)
            assert abs(x['pp']-w)<1.e-11 and abs(x['se']-std)<1.e-11
            assert std>0
            diffs.append(abs(z-w)/std)
            cnt+=1
    mx=np.stack(diffs).max(0)
    assert cnt==20 and a['estimable']==20 and abs(a['critical']-np.sort(mx)[int(np.ceil(.95*(reps-1)))])<1.e-11
    same=aggregate([(ix,np.ones_like(x)) for ix,x in segments],18)
    assert same['estimable']==0 and all(r['joint'] is None for r in same['items'].values())
    # Same slot in two different tasks is a provenance error.
    raw=np.tile(np.arange(2560),8).reshape(8,2560)
    for j,c in enumerate(index(raw)):
        assert np.array_equal(raw.ravel().reshape(8,5,512)[:,j,:].ravel()-j*512,c)
    raw[1,512]=0
    try:index(raw)
    except AssertionError:pass
    else:raise AssertionError('cross-task slot')
    z=cell(np.array([0,0,0,2,3,1,2]),np.array([0,0,1,1,0,0,3]))
    assert z['change']==[1,1,-2,0] and z['saved']==z['both']==2 and z['lost']==1
    print('CLEAN_SERIES_OK',reps,cnt)


if __name__=='__main__':test()
