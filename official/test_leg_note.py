"""Authenticate both stages and verify that failures, clocks and gate limits balance."""
from pathlib import Path
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
import sys
import numpy as np
from leg_note import verify,render,check_results,DRAWS


def test(root):
    ab=verify(root)
    sink=StringIO()
    with redirect_stdout(sink):
        render(*ab)
    assert sink.getvalue().count('\n| 76–80 |')==4
    for data in ab:
        cost=data['gate']['groups']['price']['total']
        t=data['traffic']['groups']['price']['total']
        assert t['selected']==t['replaced'] and 0<t['steps']<DRAWS
        assert t['steps']==cost['steps'] and t['selected']==sum(q['selected'] for q in data['traffic']['groups']['price']['by_task'])
        b=data['binary']['groups']['price']['all']
        assert b['opposite']+b['both']<=b['split']<=t['selected']
        for kind in ('plain','normalized'):
            z=b[kind]
            np.testing.assert_allclose(z['cost_adjusted'],(1+b['overhead'])*(1-z['saved'])-1,atol=1.e-12)
        for key in ('roots','extra','steps','total_steps','selected','cross_steps','censored','past'):
            copy=deepcopy(data)
            copy['traffic']['groups']['price']['total'][key]+=1
            try:
                check_results(copy,4000)
            except AssertionError:
                continue
            raise AssertionError('bad counter passed '+key)


if __name__=='__main__':
    test(Path(sys.argv[1]))
    print('LEG_NOTE_OK')
