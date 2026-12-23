"""Four-cell differences must keep signs, scale and within-slot pairing."""
import numpy as np
from blend_grid import GRID,fit,identities


def test():
    identities()
    ids=np.tile(np.arange(4096)//2,(5,1))
    ys={k:np.zeros_like(ids,dtype=bool) for row in GRID for k in row}
    ys['ordinary'][:]=True
    ys['blendlow'][:]=True
    ys['widehigh'][:,::2]=True
    ys['mild'][:,::2]=True
    d=fit(ys,ids,100)
    assert d['blendlow']['macro']['pp']==150.
    assert d['blendlow']['macro']['interval']==[150.,150.]
    assert d['blendlow_vs_history']['net']==10240
    assert d['blendlow_vs_split']['won']==20480
    assert d['widehigh']['macro']['interval']==[150.,150.]
    assert d['widelow']['macro']['pp']==50.
    assert d['blendhigh']['macro']['pp']==100.
    assert d['mean']['macro']['interval']==[112.5,112.5]
    assert d['mean']['net']==23040.
    rev=fit({k:~v for k,v in ys.items()},ids,100)
    for k,r in d.items():
        assert rev[k]['net']==-r['net']


if __name__=='__main__':
    test()
    print('BLEND_GRID_OK')
