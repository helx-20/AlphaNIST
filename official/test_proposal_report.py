"""Compare the sampler's decile assignment with the independent endpoint implementation."""
from pathlib import Path
import sys,numpy as np
import torch
from proposal_report import independently_flatten,stamp,BANK,check,REFERENCE,parent_risk,score_table
from proposal_draw import evidence,FIRST,locked,NEW


def check_fixture(root,f):
    raw=evidence(f,FIRST)
    rows=raw['model']['bins']
    q=score_table(check(root,BANK)['cells'],parent_risk(root,'growplain',REFERENCE)['scores'])[1].numpy()
    z=independently_flatten(q,rows)
    assert stamp(z)==NEW
    np.testing.assert_array_equal(z,locked(q,rows))
    old=rows[1]['high']
    rows[1]['high']=rows[2]['high']
    try:
        independently_flatten(q,rows)
    except AssertionError:
        rows[1]['high']=old
    else:
        raise RuntimeError('invalid endpoints accepted')
    print('all slot probabilities rederived from stored decile endpoints')


if __name__=='__main__':
    torch.set_num_threads(2)
    check_fixture(*map(Path,sys.argv[1:3]))
