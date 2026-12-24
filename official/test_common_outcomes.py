"""Common-scale change contrasts: age, sign, aliasing, and shared-slot numerical checks."""
import numpy as np
from common_outcomes import design,analyze,tags,TYPES
from long_panel import indicators
from rank_sensitivity import draw


def run():
    r=np.random.default_rng(77)
    for end in (72,76):
        ages,names,rules=design(end)
        assert ages[-1]==end and len(names)==(7 if end==72 else 11)
        assert rules['fixed_minus_native_plain_69']==rules['gap_shift_69']
        assert 'fixed_minus_native_official_69' not in rules
        slot=np.broadcast_to(np.arange(90)//3,(5,5,90))
        data={k:indicators(r.integers(0,3,size=slot.shape),np.full(slot.shape,375)) for k in names}
        d=analyze(data,slot,rules,200)
        c=d['contrasts']
        def change(k):
            return np.array([c[k][f]['net'] for f in TYPES])
        for a in ages:
            for b in ages:
                if b<=a:
                    continue
                u=f'{a}_{b}'
                for t in ('native','common'):
                    np.testing.assert_array_equal(change(t+'_gap_change_'+u),
                        change(t+'_plain_'+u)-change(t+'_official_'+u))
                np.testing.assert_array_equal(change('composition_gap_change_'+u),
                    change(f'gap_shift_{b}')-change(f'gap_shift_{a}'))
                np.testing.assert_array_equal(change('composition_gap_change_'+u),
                    change('composition_plain_'+u)-change('composition_official_'+u))
        k='common_gap_'+str(end)
        o,p=tags(end)[1]
        gap=data[p]['clean'].astype(int)-data[o]['clean']
        item=c[k]['clean']
        assert item['net']==int(gap.sum())
        boot=draw(gap[...,None],slot,200)
        np.testing.assert_allclose(item['single'],np.percentile(boot,[2.5,97.5]),atol=1.e-12)
        assert 0<d['multiplier']<6 and d['family']==len(c)
        print(ages,len(names),len(c),'comparisons ok')


if __name__=='__main__':
    run()
