"""Require the actual offsets and all five task probabilities for every stage."""
import json
from pathlib import Path

import numpy as np
from catalog_traffic import gather,verify_draws


def test():
    base=[.2]*5
    other=[.4]+[.15]*4
    a=dict(stage_draws=[4,3],versions=[4],total_draws=7)
    b=dict(stage_draws=[1,2],versions=[1],total_draws=3)
    counts,q=verify_draws([a,b],[base,other])
    assert counts==[5,5]
    np.testing.assert_allclose(q,[.3]+[.175]*4)
    for wrong,proposals in [(dict(a,versions=[5]),[base,other]),
                            (dict(a,total_draws=8),[base,other]),
                            (dict(a,stage_draws=[7,0]),[base,other]),
                            (a,[other]),(a,[base,other[:-1]+[.16]])]:
        try:
            verify_draws([wrong,b],proposals)
        except AssertionError:
            continue
        raise ValueError('Invalid version or probability')
    folder=Path(__file__).resolve().parent
    result=gather(folder,36)
    assert result==json.loads((folder/'catalogTraffic36.json').read_bytes())
    assert [len(v['laws']) for v in result['arms'].values()]==[3,3,3,1]


if __name__=='__main__':
    test()
    print('Catalog segment offsets, laws and live 36-update records passed.')
