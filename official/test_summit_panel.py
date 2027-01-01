"""Small exact fixed-slot tests, plus a full read of the original reference."""
from pathlib import Path
import sys, json
import numpy as np
import torch
import summit_panel as m


def test():
    slots=np.tile(np.array([0,0,1,2,2,2,3,3]),(5,5,1))
    y={97:slots<=1,100:slots==1,120:slots<=2}
    result=m.estimate(y,slots,5000)
    assert result['family']==3
    for k,value,g,l in [('100_97',-25,0,50),('120_100',62.5,125,0),('120_97',37.5,75,0)]:
        row=result['detail'][k]
        assert row['net']==g-l and row['loss']==l and row['gain']==g
        assert row['bank_delta']==row['task_delta']==[(g-l)//5]*5
        assert result['items'][k]['pp']==value
        assert result['items'][k]['joint'][0]<value<result['items'][k]['joint'][1]
    r=m.estimate(dict.fromkeys(y,y[97]),slots,100)
    assert r['critical'] is None and all(v['joint'] is None for v in r['items'].values())
    for n in [97,99,112,121]:
        try:
            m.models(None,n)
        except AssertionError:
            continue
        raise AssertionError(n)
    print('3 paired contrasts; tied outcomes; malformed points OK')


def reference(root):
    sample=json.loads((m.HERE/'stride97ppo97.json').read_bytes())
    # Reread 96/97 as a smoke test of the original host and lane correspondence.
    def archive(base,n):
        return {k:m.prior_source(base,k) for k in ('a97ppo97','a97ppo96')}
    from stride_source import device
    old,original_device=m.models,m.device
    m.device=device
    try:
        m.models=archive
        result=m.run(root,96)
        assert result['totals']['a97ppo96']==sample['totals']['a97ppo96']
        print('97k and 96k aligned',result['pair']['net'])
    finally:
        m.models,m.device=old,original_device


if __name__=='__main__':
    torch.set_num_threads(2)
    test()
    if len(sys.argv)>1:
        reference(Path(sys.argv[1]))
