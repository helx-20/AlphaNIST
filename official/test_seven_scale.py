"""All seven models retain the original evaluation card schedule under the same scale factor."""
import numpy as np
from seven_scaled_stats import ALL,START,CELLS,compare,effects,SEED,PAIRS
from seven_scale import CARDS,ARMS,SEEDS,PLANS,HERE,label,digest
from seven_scaled_note import entry
from seven_source import parse,device


def test():
    for f,h in PLANS.items():
        assert digest(HERE/f)==h
    assert [parse(label(m)) for m in ARMS]==[(96,m,100) for m in ARMS]
    assert all([device(label(m),s) for s in SEEDS]==CARDS for m in ARMS)
    rng=np.random.default_rng(5)
    slots=rng.integers(0,18,(5,5,40))
    rows={m:{'clean':rng.random(slots.shape)>.2} for m in (START,*CELLS)}
    out=compare(rows,slots,300)
    assert out['seed']==SEED==970101 and out['family']==12
    assert list(out['keys'])==list(ALL)
    for m,n in PAIRS:
        k=m+'_'+n
        a,b=(rows[out['keys'][z]]['clean'].astype(float) for z in (m,n))
        np.testing.assert_allclose((a-b).mean()*100,out['items'][k]['pp'],atol=1.e-10)
        assert '[' in entry(out['items'][k])
    print('20 device bindings, 12 signs and seeded slot draws passed')


if __name__=='__main__':
    test()
