"""Check round omissions against independently rebuilt three-round contrasts."""
import numpy as np
from twin_cross_note import NAMES,AGES,CODES,omit_round,effects,TASKS


def test():
    assert TASKS[-1]=='RJ45'
    rng=np.random.default_rng(970491)
    for j in range(64):
        rec={(m,a):rng.multinomial(20480,[.99,.008,.002],size=5).T for m in CODES for a in AGES}
        success=np.array([[rec[m,a][0].sum() for m in CODES] for a in AGES])
        left,raw=omit_round(effects(success),rec)
        for i,a in enumerate(AGES):
            sub=effects(success[np.arange(4)!=i].sum(0))
            for name in NAMES:
                assert abs(left[name][i]*3-sub[name])<1.e-9
            for g,x in raw.items():
                p,q=g.split('_')
                assert x[i,0,-1]==rec[p,a][0,-1]-rec[q,a][0,-1]
    print('64 sensitivity cases OK')


if __name__=='__main__':
    test()
