"""One GPU for all seven 100k policies at 0.6 scale, reuse only matching records."""
import numpy as np
from seven_scaled_stats import ALL,START,CELLS,compare,effects,SEED,PAIRS
from seven_scale import CARDS,ARMS,SEEDS,PLANS,HERE,label,digest,CONTROLS,stamp,evaluation,prior,job
from seven_scaled_note import entry
from seven_source import parse,device


def inspect_entry():
    from unittest.mock import patch
    import seven_scale_panel as api
    from pathlib import Path
    with patch.object(api,'reference',return_value=(None,None,None,None)), \
         patch.object(api,'digest',side_effect=FileNotFoundError) as first:
        try:
            api.inspect(None,'seven')
        except FileNotFoundError:
            first.assert_called_once_with(Path('hundredScaleCheck103.json'))
        else:
            raise AssertionError('missing input accepted')


def test():
    inspect_entry()
    for f,h in PLANS.items():
        assert digest(HERE/f)==h
    assert [parse(label(m)) for m in ARMS[3:]]==[(96,m,100) for m in ARMS[3:]]
    assert all([device(label(m),s) for s in SEEDS]==CARDS for m in ARMS[3:])
    for k,m in CELLS.items():
        assert stamp(k)['stage']==m
        for i,s in enumerate(SEEDS):
            reused=m in CONTROLS and i in (2,4)
            assert evaluation(k,s)==(prior(k) if reused else k)
            for g in ((0,1) if reused else (0,)):
                try:
                    job(None,'original',k,s,g)
                except AssertionError:
                    continue
                raise AssertionError('mismatched GPU or duplicate control')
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
    print('35 device bindings, 12 signs and seeded slot draws passed')


if __name__=='__main__':
    test()
