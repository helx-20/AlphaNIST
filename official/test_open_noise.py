"""Test the restricted triad against all three registered contrasts, with and without reversals."""
import numpy as np
from noise_cross import CROSS,NATIVE
import noise_effect
from open_noise import OLD,MIX,NEW,PARTS,FIELDS,measure


def main():
    ids=np.broadcast_to([1,1,3,4],(5,5,4))
    def row(y):
        label=np.broadcast_to(y,ids.shape)
        return np.stack([label,np.where(label==2,375,92)])
    sample={OLD:row([0,1,1,2]),MIX:row([1,0,0,0]),NEW:row([0,0,1,0])}
    counts,out=measure(sample,ids,200)
    ref={k:sample.get(k,sample[NEW]) for k in (*NATIVE,*CROSS)}
    totals,items=noise_effect.measure(ref,ids,200)
    assert counts=={k:totals[k] for k in sample}
    assert out=={p:items['selected'][p] for p in PARTS}
    assert out['scale_first']['clean']['won']==75 and out['scale_first']['clean']['lost']==25
    assert out['actor_second']['clean']['net']==0
    assert out['scale_first']['timeout']['net']==-25
    assert out['actor_second']['clean']['won']==out['actor_second']['clean']['lost']==25
    sample[MIX]=sample[NEW]
    z=measure(sample,ids,200)[1]
    for f in FIELDS:
        assert z['actor_second'][f]['macro']['interval']==[0.,0.]
        assert z['native'][f]['net']==z['scale_first'][f]['net']
    print('registered decomposition, reversals and repeated slots passed')


if __name__=='__main__':
    main()
