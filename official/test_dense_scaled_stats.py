from dense_scaled_stats import START,compare,CELLS
import numpy as np


def test():
    gen=np.random.default_rng(3)
    slots=gen.integers(0,23,(5,5,80))
    def indicator(c):
        return {'clean':gen.random(slots.shape)<c}
    entries={m:indicator(.5+.06*i) for i,m in enumerate([START,*CELLS])}
    data=compare('all',entries,slots,200)
    first=compare('base',dict(list(entries.items())[:4]),slots,200)
    for label,t in data['items'].items():
        l,r=(data['keys'][k] for k in label.split('_'))
        expected=100*(entries[l]['clean'].mean()-entries[r]['clean'].mean())
        assert np.isclose(t['pp'],expected) and t['joint'][0]<t['pp']<t['joint'][1]
    for k,t in first['items'].items():
        assert all(np.isclose(data['items'][k][m],t[m]) for m in ('pp','se'))
    assert first['family']==6 and data['family']==14
    entries[list(CELLS)[0]]=entries[START]
    assert compare('all',entries,slots,200)['items']['P_S']['joint'] is None
    print('separate noise contrasts OK')


if __name__=='__main__':
    test()
