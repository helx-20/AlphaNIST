"""Paired bootstrap of episode clusters, conditional on the three fitted seeds."""
import numpy as np
from step_model import auc


def components(y,e,p):
    """Count positive-negative step comparisons by source episode pair."""
    pos=y==1
    neg=~pos
    a,ai,ac=np.unique(e[pos],return_inverse=True,return_counts=True)
    b,bi,bc=np.unique(e[neg],return_inverse=True,return_counts=True)
    assert len(np.intersect1d(a,b))==0
    rows=[]
    for i in range(len(a)):
        v=np.sort(p[pos][ai==i])
        wins=len(v)-.5*(np.searchsorted(v,p[neg],"left")+np.searchsorted(v,p[neg],"right"))
        rows.append(np.bincount(bi,weights=wins,minlength=len(b)))
    mat=np.stack(rows)
    assert np.isclose(mat.sum()/(pos.sum()*neg.sum()),auc(y,p))
    return mat,ac,bc


def intervals(y,e,predictions):
    mats={}
    for n,scores in predictions.items():
        blocks=[]
        for pred in scores:
            matrix,ac,bc=components(y,e,pred)
            blocks.append(matrix)
        mats[n]=np.mean(blocks,axis=0)
    rng=np.random.default_rng(8913)
    samples={n:[] for n in mats}
    for _ in range(50):
        a=rng.multinomial(len(ac),np.ones(len(ac))/len(ac),100).astype(float)
        b=rng.multinomial(len(bc),np.ones(len(bc))/len(bc),100).astype(float)
        for n,mat in mats.items():
            samples[n].extend(((a@mat)*b).sum(1)/((a@ac)*(b@bc)))
    delta=np.subtract(samples[12800],samples[6400])
    return dict(positive_episodes=len(ac),negative_episodes=len(bc),
                mean_gain=float((mats[12800]-mats[6400]).sum()/ac.sum()/bc.sum()),
                paired95=np.quantile(delta,[.025,.975]).tolist())
