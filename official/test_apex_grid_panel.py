"""Independent trial-expanded bootstrap, all six directed transitions and five holdouts."""
import numpy as np
from apex_grid_panel import choose,analyze,LABELS

def test():
    ix=np.tile([0,0,2,3,4,4,6,7,7],(5,5,1))
    y=np.random.default_rng(64).integers(0,6,size=(*ix.shape,4))
    d=analyze(y,ix,100)
    assert d['table']['family']==18 and d['seed']==979246
    assert choose(np.ones((5,4),int))['indices']==[3]*5
    score=(y==0).sum((1,2))
    for i,p in enumerate(d['held']['indices']):
        assert max((sum(np.delete(score[:,j],i)),j) for j in range(4))[1]==p
        assert score[i,p]==d['held']['by_bank'][i]
    shifted=score.copy()
    shifted[2,0]+=999
    assert choose(shifted)['indices'][2]==d['held']['indices'][2]
    c=np.select([y==0,y<=3,y==4],[0,1,2],3)
    rng=np.random.default_rng(979246)
    vals=np.stack([c==a for a in (0,1,3)],axis=-1)
    trial=np.zeros((100,4,3))
    for b in range(5):
        for t in range(5):
            ids=ix[b,t]
            unique=np.unique(ids)
            for i,draw in enumerate(rng.choice(unique,size=(100,len(unique)))):
                indices=np.concatenate([np.flatnonzero(ids==n) for n in draw])
                trial[i]+=vals[b,t,indices].mean(0)*4
    z=[]
    for a in range(4):
        for b in range(a+1,4):
            key=LABELS[a]+'_'+LABELS[b]
            mat=np.asarray(d['transfers'][key]['all'])
            assert mat.shape==(4,4)
            for row in range(4):
                for col in range(4):
                    assert mat[row,col]==np.sum((c[...,b]==row)&(c[...,a]==col))
            for k,(e,title) in enumerate([(0,'success'),(1,'force'),(3,'timeout')]):
                v=d['table']['items'][key+'_'+title]
                mu=100*(mat[:,e].sum()-mat[e].sum())/ix.size
                draws=trial[:,a,k]-trial[:,b,k]
                se=draws.std(ddof=1)
                np.testing.assert_allclose([v['pp'],v['se']],[mu,se],atol=1e-11)
                z.append(np.abs(draws-mu)/se)
    np.testing.assert_allclose(np.quantile(np.max(z,axis=0),.95),d['table']['critical'])
    print('18 comparisons, transition signs, holdouts and tie breaking OK')

if __name__=='__main__':
    test()
