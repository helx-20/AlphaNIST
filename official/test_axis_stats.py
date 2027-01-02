"""Direct enumeration of all binary outcome tables and all six factor orders."""
import itertools
import numpy as np
from axis_stats import CASES,PARTS,NAMES,expand,analyze


def test():
    assert CASES==('old','mean','four','mfour','other','mother','scale','new')
    borders=tuple(itertools.permutations((1,2,4)))
    for bits in itertools.product((0,1),repeat=8):
        z=expand(bits)
        for name,i in PARTS:
            diff=0
            for p in borders:
                mask=sum(p[:p.index(i)])
                diff+=bits[mask+i]-bits[mask]
            assert z[name]==diff/6.
    rng=np.random.default_rng(100325)
    slots=np.arange(102400).reshape(5,5,4096)%7506
    draw=lambda: rng.choice([0,1,2],size=slots.shape,p=[.993,.005,.002])
    base=draw()
    data={n:{k:draw() for k in CASES[1:]} for n in NAMES}
    data[NAMES[0]]['four']=base.copy()
    z=analyze(slots,base,data,100)
    assert z['stats']['family']==85
    assert z['stats']['items'][NAMES[0]+'_four_0']['joint'] is None
    for n in NAMES:
        c=expand([int((y==0).sum()) for y in [base,*[data[n][k] for k in CASES[1:]]]])
        for k,t in c.items():
            assert abs(z['stats']['items'][n+'_'+k]['pp']*1024.-t)<1.e-9
    print('AXIS_STATS_OK',len(borders),256)


if __name__=='__main__':test()
