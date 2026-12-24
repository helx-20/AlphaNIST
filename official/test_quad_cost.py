from quad_cost import blocks
from pathlib import Path
import sys
import numpy as np


def run():
    a=[float(np.float32(x)) for x in (1.e-5,1.00000006e-5,3.e-5)]
    lines=['other']+[f'AUDIT {32*(i+1)} [0, 0] lr {a[i%3]}' for i in range(1001)]
    for i in range(1001):
        for u in (74,75):
            lines.append(f'POOL_UPDATE {u} {i+1} 0.006 {a[(i+1)%3]}')
    rates,z=blocks(lines,1001,a[2],2,a[0])
    assert len(rates)==2 and len(rates[0])==1001 and z['all']['near_floor']==667
    assert [s['n'] for s in z['windows']]==[1000,1]
    for bad,final in [(lines,a[0]),(lines, a[1]),([*lines[:-1],lines[-1].rsplit(" ",1)[0]+" 1.1e-5"],a[2]),(lines[::-1],a[2]),(lines[1:-1],a[2]),
                      ([*lines[:3],lines[3].replace('lr ','lr nan '),*lines[4:]],a[2])]:
        try:
            blocks(bad,1001,final,2,a[0])
        except AssertionError:
            continue
        raise AssertionError('accepted bad rates')
    if len(sys.argv)>1:
        from quad_cost import summarize
        for n in (36,4000):
            print(n,summarize(Path(sys.argv[1]),n,2)['end_rates']['all'])
    print('checked iteration boundaries, LR floor, terminal rate and nonfinite inputs')


if __name__=='__main__':
    run()
