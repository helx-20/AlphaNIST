"""Check factorial signs against constructed task and bank changes and an erroneous contrast."""
import numpy as np
from plateau_compare import A,B,C,D,PAIRS,TYPES,identities,contrasts


def run():
    rng=np.random.default_rng(768485)
    for full in [False,True]:
        names=[A,B,C,D]+(list(PAIRS) if full else [])
        x={m:rng.integers(-20,20,(5,5)) for m in names}
        data={}
        for k,row in contrasts(full).items():
            assert sum(row.values())==0
            a=sum(x[m]*v for m,v in row.items())
            data[k]={f:dict(net=int(a.sum()),by_task=a.sum(0).tolist(),by_bank=a.sum(1).tolist()) for f in TYPES}
        identities(data)
        if full:
            expected=(x['t85b']-x['t85a'])-(x[C]-x['t85c'])
            assert data['small_minus_large']['clean']['net']==expected.sum()
        data['end']['by100']['by_bank'][2]+=1
        try:
            identities(data)
        except AssertionError:
            pass
        else:
            raise AssertionError('missed inconsistent time endpoint')
    print('All raw and common-noise contrast identities passed')


if __name__=='__main__':
    run()
