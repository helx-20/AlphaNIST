"""Exercise all contrasts, including a shrinking cooldown that reverses the open-stage gain."""
import numpy as np
from duration_panel import ARMS,END,STAGES,label,contrasts,schedule,measure
from development_pairs import estimate


def test():
    assert [label('plain',k) for k in schedule(69)]==[
        'flowplain58','flowplain59','growplain60','growplain64','growplain65','moreplain68','moreplain69','moreplain65']
    assert label('flat',65)=='even65' and label('flat',69)=='moreflat69'
    for last in (65,69):
        for arms in (ARMS,ARMS[:2],('plain',),('tree',),('flat',)):
            forms=contrasts(arms,last)
            for m in arms:
                for age in END[1:]:
                    if age>last:
                        continue
                    for key in ('open','end','four','cool','cool_change'):
                        assert f'{m}_{key}_{age}' in forms
                    if m!='flat':
                        assert (f'{m}_gap_change_{age}' in forms)==('flat' in arms)
    rng=np.random.default_rng(270)
    shape=(5,5,32)
    slots=rng.integers(0,18,size=shape)
    panel={}
    for m in ARMS:
        for age in schedule(69):
            x=rng.integers(0,14,size=shape)
            panel[label(m,age)]=dict(clean=x>1,timeout=x==0,safety=x==1,by100=x>3)
    # Match the public lane counts by tiling each toy lane into copies of one physical slot.
    slots=np.repeat(slots,128,axis=-1)
    for d in panel.values():
        for key in d:
            d[key]=np.repeat(d[key],128,axis=-1)
    rep=measure(panel,slots,ARMS,69,100)
    rows=rep['comparisons']
    assert rep['groups']['end']['labels']==[f'{m}_end_{a}' for m in ARMS for a in (65,69)]
    assert rep['groups']['gap_change']['labels']==[f'{m}_gap_change_{a}' for m in ARMS[:2] for a in (65,69)]
    selected=['tree_end_65','flat_open_69','plain_four_change_69','tree_cool_change_69','tree_gap_change_69']
    alt=estimate({k:v['clean'] for k,v in panel.items()},slots,{k:rows[k]['terms'] for k in selected},100)
    for k,v in alt.items():
        assert rows[k]['net']['clean']==v['net'] and rows[k]['clean_by_task']==v['by_task']
        np.testing.assert_allclose(rows[k]['interval'],v['macro']['interval'],atol=1e-10,rtol=0)
    for m in ARMS:
        def val(k):
            return rows[m+'_'+k]['net']['clean']
        assert val('eight_69')==val('four_69')+val('four_65')
        assert val('early_69')+val('late_69')==val('four_69')
        assert val('four_change_69')==val('four_69')-val('four_65')
        for age,n in ((65,6),(69,4)):
            p=str(age)
            assert rows[m+'_open_'+p]['thousands']==n
            assert rows[m+'_four_'+p]['thousands']==4
            assert val('cool_change_'+p)==val('cool_'+p)-val('cool_'+str(age-n))
            if m!='flat':
                assert val('gap_change_'+p)==val('end_'+p)-rows['flat_end_'+p]['net']['clean']
    # Construct 20 extra openings, but only 10 after closing (down from 15 before).
    for age,n in ((58,5),(59,15),(64,25),(65,10)):
        x=np.arange(slots.size).reshape(slots.shape)<n
        panel[label('plain',age)]=dict(clean=x,timeout=~x,safety=x&False,by100=x)
    reduced={label('plain',k):panel[label('plain',k)] for k in schedule(65)}
    q=measure(reduced,slots,('plain',),65,100)['comparisons']
    assert [q['plain_'+k+'_65']['net']['clean'] for k in ('open','cool_change','end')]==[20,-25,-5]


if __name__=='__main__':
    test()
    print('All stage labels, paired intervals, cooldown and relative-gap identities passed.')
