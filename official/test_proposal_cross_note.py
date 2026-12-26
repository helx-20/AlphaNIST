"""Check the renderer with algebraic and repeated-trajectory controls only."""
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import numpy as np
from test_proposal_cross import fixture,reject
from proposal_cross_cost import extract,aggregate
from proposal_cross_note import validate,show
from proposal_cross_stats import REPS,SEED,SIZES,intervals


def run(folder):
    d,f,t=fixture(folder)
    t.update(reps=REPS,seed=SEED,clusters=list(SIZES))
    validate(t,d,f)
    base=np.array(t['counts'])/1024.
    t.update(intervals(base,base+np.random.default_rng(0).normal(size=(REPS,8,4))))
    validate(t,d,f)
    a,b=[json.loads((folder/(k+'LedgerS74U4000.json')).read_bytes()) for k in ('sprint','fixed')]
    r=extract(a,b,74)
    with redirect_stdout(StringIO()) as stream:
        show({'statistics':t,'resources':{'76':r,'80':r,'all':aggregate(r,r)}})
    txt=stream.getvalue()
    assert txt.count('未分出')==9 and '2,295,232' in txt
    assert '1.26' in txt and '-13.83' in txt
    for key in t['rows']:
        z=deepcopy(t)
        z['rows'][key]['joint'][1]+=.001
        reject(lambda:validate(z,d,f))
    print('Nine paired intervals, both cost decompositions and pooled counts passed')


if __name__=='__main__':
    run(Path(__file__).resolve().parent)
