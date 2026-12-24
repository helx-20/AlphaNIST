import numpy as np
from history_margin import moving,paired,label


def test():
    for a,m,n in [(58,'flowplain58','adaptive58'),(59,'growplain59','adaptive59'),
                  (65,'moreplain65','span65'),(69,'r73plain69','span69'),
                  (73,'r77plain73','a73ppo73'),(74,'r77plain74','a77ppo74'),
                  (101,'r105plain101','a101ppo101')]:
        assert label('risk',a)==m and label('official',a)==n
    sequence=[206,1,85,71,9,-5]
    assert moving(sequence)[:4].tolist()==[103.,69.,73.,90.75]
    x=np.stack((sequence,-np.asarray(sequence)))
    assert np.array_equal(moving(x)[0],-moving(x)[1])
    slots=np.broadcast_to(np.arange(4096)%48,(5,5,4096))
    raw=[np.full(slots.shape,t,np.int8) for t in (1,-1,0,1,-1)]
    rows,r=paired(raw,slots,[int(x.sum()) for x in raw],100)
    assert r<1e-10
    assert [a['n'] for a in rows]==[2,3,4,4,4]
    assert [a['pp'] for a in rows]==[50.,0.,0.,25.,-25.]
    print('source keys, shared prefix, four-point averaging and paired cancellation passed')


if __name__=='__main__':
    test()
