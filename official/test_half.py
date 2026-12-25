"""Selection is fixed before the midpoint and every contrast is directional."""
from pathlib import Path
import json,sys
from copy import deepcopy
from half_source import HALF,endpoint
from half_note import check
from half_report import design


def reject(fn,*args):
    try:
        fn(*args)
    except (AssertionError,KeyError):
        return
    raise AssertionError('corrupted data passed')


def smoke():
    z=design()
    assert HALF=={'h78r':'r','h78o':'o'}
    assert z=={'h78r_2':{'h78r':1,'g78r2':-1},'h78r_3':{'h78r':1,'g78r3':-1},
               'h78o_2':{'h78o':1,'g78o2':-1},'h78o_3':{'h78o':1,'g78o3':-1},
               'risk_official':{'h78r':1,'h78o':-1}}
    reject(endpoint,Path.cwd(),'g78r2')


def actual(root):
    d=json.loads((root/'halfResult78.json').read_bytes())
    g=json.loads((root/'noiseGrid78full.json').read_bytes())
    check(d,g)
    changes=[lambda x:x['contrasts']['h78r_2']['clean']['by_bank'].__setitem__(0,40960),
             lambda x:x['contrasts']['h78o_3']['clean']['joint'].__setitem__(1,-300.),
             lambda x:x['contrasts']['risk_official']['clean'].update(wins=102401),
             lambda x:x['contrasts']['risk_official'].update(coefficients={'h78o':1,'h78r':-1}),
             lambda x:x['totals']['h78r']['safety'].__setitem__(1,-1),
             lambda x:x.update(family=36)]
    for change in changes:
        copy=deepcopy(d)
        change(copy)
        reject(check,copy,g)


if __name__=='__main__':
    smoke()
    if len(sys.argv)>1:
        actual(Path(sys.argv[1]))
    print('HALF_OK')
