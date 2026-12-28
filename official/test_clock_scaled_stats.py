from clock_scaled_stats import START,compare,CELLS
import numpy as np


def test():
    gen=np.random.default_rng(3)
    slots=gen.integers(0,23,(5,5,80))
    def indicator(c):
        return {'clean':gen.random(slots.shape)<c}
    entries={m:indicator(.5+.06*i) for i,m in enumerate([START,*CELLS])}
    data=compare('clock',entries,slots,200)

    for label,t in data['items'].items():
        l,r=(data['keys'][k] for k in label.split('_'))
        expected=100*(entries[l]['clean'].mean()-entries[r]['clean'].mean())
        assert np.isclose(t['pp'],expected) and t['joint'][0]<t['pp']<t['joint'][1]
    assert data['family']==9
    assert set(data['items'])=={'F_DR','A_DR','A_F','F_D','A_D','F_P','A_P','F_start','A_start'}
    print('CLOCK_9_PAIRS_OK')


if __name__=='__main__':
    test()
