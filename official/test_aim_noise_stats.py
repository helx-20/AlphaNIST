"""Enumerate binary outcomes for the two replacement orders and the six-way decomposition."""
from itertools import product
import numpy as np
from aim_noise_stats import AGES,FOUR,TWO,ORDER,effects,estimate,draw_by_task,SEED,decode,transitions


def test():
    keys=['pp','jj','jp','pj','ip','ep','sp','zp','ss']
    x=np.array(list(product((False,True),repeat=len(keys))))
    d=dict(zip(keys,x.T.astype(float),strict=True))
    y=np.stack([d.get(k,x[:,0]) for k,a in ORDER],-1)
    out=effects(y)
    assert tuple(out)==FOUR+TWO
    p,j,u,v,i,e,s,z,o=[d[t] for t in keys]
    answers=(j-p,u-p,j-v,j+p-u-v,((u-p)+(j-v))*.5,((j-u)+(v-p))*.5,
             j-u,v-p,u-i,u-e,i-e,e-p,u-s,e-p,i-z-e+p,u-s-i+z,i-z,s-z,s-p,j-o,j-u+s-o)
    for (k,w),a in zip(out.items(),answers,strict=True):
        np.testing.assert_array_equal(w,np.repeat(a[:,None],4 if k in FOUR else 2,axis=1))
    rng=np.random.default_rng(84)
    slots=np.tile([0,1,1,3,4,4,4,5,6,6,8,8],(5,5,1))
    outcomes=rng.integers(0,3,size=slots.shape+(40,))
    z=estimate(outcomes,slots,300)
    assert z['stats']['family']==21
    tab=decode(z['cross'],np.asarray(z['counts']))
    for k,x0,x1 in (('noise_P','pp','pj'),('noise_J','jp','jj'),('network_P','pp','jp'),('network_J','pj','jj')):
        for j,a in enumerate(AGES):
            one=outcomes[...,ORDER.index((x0,a))]==0
            two=outcomes[...,ORDER.index((x1,a))]==0
            np.testing.assert_array_equal(tab[k]['saved'][j],(~one&two).sum((0,2)))
            np.testing.assert_array_equal(tab[k]['lost'][j],(one&~two).sum((0,2)))
    bad=transitions(outcomes)
    bad['cells'][0][1][3]+=1
    try:
        decode(bad,np.asarray(z['counts']))
    except AssertionError:
        pass
    else:
        raise AssertionError('altered joint outcomes accepted')
    # Direct resampling by expanding every selected slot with all of its original lanes.
    ref=np.zeros((300,40))
    rng=np.random.default_rng(SEED)
    for b,t in product(range(5),repeat=2):
        s=slots[b,t]
        ix=np.unique(s)
        for block in range(3):
            keys=ix[rng.integers(len(ix),size=(100,len(ix)))]
            for j,chosen in enumerate(keys):
                keep=np.concatenate([np.flatnonzero(s==k) for k in chosen])
                ref[block*100+j]+=4.*(outcomes[b,t,keep]==0).mean(0)
    np.testing.assert_allclose(draw_by_task(outcomes==0,slots,300).mean(0),ref)
    print('OK 512 paired outcomes, all 21 effects and joint slot resampling')


if __name__=='__main__':
    test()
