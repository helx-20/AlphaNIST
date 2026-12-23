"""Use repeated slots and all three outcomes to check paired changes."""
import numpy as np
from global_time import shifts


if __name__=='__main__':
    t=np.array([1,100,101,375])
    slot=np.tile(np.array([7,7,8,8]),(5,5,1))
    def row(y):
        return np.tile(np.stack([np.array(y),t]),(5,5,1,1)).transpose(2,0,1,3)
    a=row([0,1,1,2])
    b=row([1,0,0,2])
    c=row([0,1,0,1])
    panel=[dict(method=k,adaptive54=a) for k in (a,b,c)]
    d=shifts(panel,slot,200)['method']
    assert d['counts']==dict(clean=[25,50,50],safety=[50,25,50],timeout=[25,25,0],by100=[25]*3)
    x,y=d['intervals']
    assert x['change']['clean']['contrast']['macro']['pp']==25
    assert x['change']['clean']['tasks']==[5]*5
    assert y['transition']==[[25,25,0],[25,0,0],[0,25,0]]
    assert y['change']['clean']['contrast']['macro']['interval']==[0.,0.]
    assert y['change']['safety']['net']==-y['change']['timeout']['net']==25
    print('Shifts at three checkpoints verified including cancellation at a slot.')
