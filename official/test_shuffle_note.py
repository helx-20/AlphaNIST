"""Validate a mock report and exercise the release gate on the real short run when supplied."""
import copy
import contextlib
import io
from pathlib import Path
import sys
import numpy as np
from shuffle_note import validate,proof,render
from shuffle_stats import analyze,ARMS
from test_shuffle_stats import grams


def main():
    rng=np.random.default_rng(80037)
    p=rng.normal(size=(2,3,64,7))
    y=rng.normal(size=(2,3,64,9))
    e=rng.uniform(.3,1.7,size=(2,3,64,3))
    rows={m:[dict(group=[a,b],within=c) for a,b,c in e[:,i].reshape(-1,3)] for i,m in enumerate(ARMS)}
    x=dict(study=analyze(grams(p),grams(y),e),files=rows)
    assert x['study']['valid']
    validate(x)
    mod=copy.deepcopy(x)
    mod['study']['estimates']['full']['price_control']['joint'][1]+=.01
    try:
        validate(mod)
    except AssertionError:
        pass
    else:
        raise AssertionError('corrupt simultaneous endpoint')
    x['traffic']={m:dict(forks=0,children_steps=0,active=0,fresh=1,terminal=1) for m in ARMS}
    with contextlib.redirect_stdout(io.StringIO()) as out:
        render(x,dict(pilot=dict(equal=True,max_repeat=0.,max_row=0.,max_oracle=0.)))
    assert out.getvalue().count('% [')==21
    if len(sys.argv)>1:
        data=proof(Path(sys.argv[1]),'pilot')
        print(data['pilot'])
    print('SHUFFLE_NOTE_OK')


if __name__=='__main__':
    main()
