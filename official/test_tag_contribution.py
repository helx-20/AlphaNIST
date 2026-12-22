import numpy as np
from tag_contribution import resample


def run():
    slots=np.array([[[1,1,3,3],[0,0,2,2]],[[1,1,3,3],[0,0,2,2]]])
    tags=slots//2
    y=np.ones((*slots.shape,2),dtype=np.int8)
    y[tags==1]=-1
    y[:,:,:,1]=0
    v=resample(y,slots,tags,200)
    a,b,c=v['by_type'][:3]
    assert a['net']==[8,0] and a['trials']==16 and a['contribution']['pp']==25.
    assert b['net']==[-8,0] and b['rest']==a['contribution']
    assert v['full']['pp']==0. and v['radius99']>=v['radius']>0.
    assert c['trials']==0 and c['contribution']['interval']==[0.,0.]
    assert c['rest']==v['full']
    tags[0,0,1]=3
    try:
        resample(y,slots,tags,100)
    except AssertionError:
        pass
    else:
        raise RuntimeError('same slot with multiple tags')


if __name__=='__main__':
    run()
    print('TAG_CONTRIBUTION_OK')
