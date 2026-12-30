"""Independent subset expressions, fixed outcome patterns, and a complete zero-contrast panel."""
from itertools import product
import numpy as np
from pick_noise_stats import decomposed,estimate,ORDER,AGES


def test():
    rng=np.random.default_rng(17473)
    for m in (1,200):
        y=rng.normal(size=(m,len(ORDER)))
        d,e=decomposed(y)
        for a in AGES:
            value=lambda k:y[:,ORDER.index((k,a))]
            for j,f in enumerate(('network','fourth','others')):
                diffs=[]
                for bits in product('pw',repeat=2):
                    code=''.join(bits)
                    old=code[:j]+'p'+code[j:]
                    new=code[:j]+'w'+code[j:]
                    diffs.append((value(new)-value(old))/(3 if bits[0]==bits[1] else 6))
                np.testing.assert_allclose(sum(diffs),d[f'P_{f}_{a}'],atol=1e-12)
            v=(value('wrr')-value('rrr')+value('www')-value('rww'))/2
            np.testing.assert_allclose(v,d[f'R_network_{a}'],atol=1e-12)
            np.testing.assert_allclose(e[f'P_ppp_pwp_{a}'],value('pwp')-value('ppp'))
        for k,x in d.items():
            if k.endswith('mean'):
                np.testing.assert_allclose(x,(d[k[:-4]+'85']+d[k[:-4]+'86'])/2)
    slots=rng.integers(0,60,size=(5,5,97))
    y=rng.integers(0,3,size=(*slots.shape,len(ORDER)))
    ans=estimate(y,slots,100)
    assert ans['family']==21 and len(ans['direct'])==32
    assert all(v['joint'] is not None for v in ans['items'].values())
    y.fill(0)
    result=estimate(y,slots,100)
    assert result['critical'] is None and all(v['pp']==0 and v['joint'] is None for v in result['items'].values())
    print('21 contrasts, 32 edges and constant panel checked')


if __name__=='__main__':
    test()
