"""Verify each bank, tag, source and attempted duplicate before opening a rollout."""
from pathlib import Path
import boost_scale as b
import boost_scale_panel as p


def check():
    prev=p.report('denseScaleCheck97all.json')
    assert b.digest(Path('denseScaleCheck97all.json'))==b.PREVIOUS
    assert tuple(b.CELLS.values())==('backmild','forceback','backdeep','boostback')
    assert tuple(p.CODES)==('MR','CR','DR','XR')
    for key,arm in b.CELLS.items():
        assert b.stamp(key)['stage']==arm and b.label(arm)=='w88'+arm+'88'
        for i,seed in enumerate(b.SEEDS):
            already=arm in b.CONTROLS and i in (2,4)
            name=b.evaluation(key,seed)
            if already:
                assert name=='u97'+arm+'88' and prev['records'][i]['logs'][name]['gpu']==1
            else:
                assert name==key
            for bad in ([0,1] if already else [0]):
                try:
                    b.job(None,'original',key,seed,bad)
                except AssertionError:
                    continue
                raise AssertionError('duplicate or device mismatch')
    print('20 bank assignments, four old record bindings and source stamps passed')


if __name__=='__main__':
    check()
