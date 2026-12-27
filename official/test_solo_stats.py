"""Test the six-arm resolution with and without interactions."""
import numpy as np
from solo_stats import AGES,CODES,NAMES,contrast,analyze


def main():
    r=np.random.default_rng(93123)
    x=r.uniform(0.,100.,size=(100,24))
    y=contrast(x)
    assert set(y)==set(NAMES)
    names=dict(zip(CODES,x.reshape(100,6,4).transpose(1,0,2)))
    for k,z in y.items():
        effect,window=k.rsplit('_',1)
        if effect=='pull':
            row=names['I']-names['I0']-(names['E']-names['P'])
        elif effect=='advice':
            row=names['J']-names['J0']-(names['I']-names['I0'])
        else:
            i,j=effect.split('_')
            row=names[i]-names[j]
        wanted=row.mean(-1) if window=='mean' else row[:,AGES.index(int(window))]
        np.testing.assert_allclose(z,wanted,rtol=0,atol=1.e-12)
    slots=r.integers(32,size=(5,5,127))
    z=r.integers(0,3,size=(*slots.shape,24))
    result=analyze(z,slots,300)
    for t in range(4):
        tab=np.array(result['switches'][t]).sum(0)
        gain=tab[1:,0].sum()-tab[0,1:].sum()
        np.testing.assert_allclose(gain/slots.size*100.,result['items'][f'J_J0_{73+t}']['pp'])
    z[...,20:24]=z[...,12:16]
    same=analyze(z,slots,300)
    assert not same['added_split'] and same['items']['J_J0_mean']['joint'] is None
    print('solo: 50 comparisons, identical outcomes and transitions passed')


if __name__=='__main__':
    main()
