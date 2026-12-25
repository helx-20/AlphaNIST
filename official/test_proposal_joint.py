"""A hand-calculated independent two-law example and recovery of the original 24 intervals."""
from pathlib import Path
import json,sys
import numpy as np
from proposal_joint import extra,run,AXES
from stream_note import match


def test(folder):
    a=np.array([[10,40,80,90,20]+[2,10,5]*4],dtype=float)
    b=np.array([[12,36,96,120,16]+[4,4,2]*4+[60,72,96,12,12]+[48,108,132]],dtype=float)
    r=extra(a,b)[0,12:]
    for j,(v0,v1,g0,g1,rev,u) in enumerate([(8,8,.5,.25,6,9),(9,10,.25,.125,8,11)]):
        old=4*v0
        new=3*v1
        both0=4.1*(v0-g0)
        both1=3.25*(v1-g1)
        direct=both1-both0
        mixed=direct+old-5*rev
        np.testing.assert_allclose(r[:,j],[direct/old,mixed/old,direct/both0,mixed/both0,
                                            both1/(4*u)-1,new/(4*u)-1,both1/new-1],atol=1.e-14)
    bad=b.copy()
    bad[0,-1]=0.
    try:
        extra(a,bad)
    except AssertionError:
        pass
    else:
        raise RuntimeError('invalid denominator accepted')
    doc=run(folder)
    match(doc,json.loads((folder/'joint32x76.json').read_bytes()))
    print('Both scales, paired baseline, mixed difference, and all strata verified')


if __name__=='__main__':
    test(Path(sys.argv[1]))
