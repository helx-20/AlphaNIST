"""Read the five original banks and reject a same-task permutation with unchanged unique counts."""
from pathlib import Path
import sys

import numpy as np
from five_banks import BANKS
from fixed_five import SEEDS
from replica_metric import check_slots
from search_scoring import expected,batch
from state_risk import load,digest


def test(root):
    rows=[]
    for seed in SEEDS:
        p=root/'fiveBanks'/str(seed)/'bank.pt'
        assert digest(p)==BANKS[seed]
        bank=load(p)
        rows.append(batch(np.stack([expected(bank['cells'].long(),seed+i) for i in range(8)])))
    slots=np.stack(rows).astype(np.int64)
    check_slots(slots)
    for i in range(5):
        changed=slots.copy()
        x=changed[i,i]
        j=int(np.flatnonzero(x!=x[0])[0])
        x[[0,j]]=x[[j,0]]
        assert np.array_equal(np.sort(changed),np.sort(slots))
        try:
            check_slots(changed)
        except AssertionError:
            continue
        raise AssertionError('permuted slots accepted')


if __name__=='__main__':
    assert len(sys.argv)==2
    test(Path(sys.argv[1]))
    print('five task-preserving permutations rejected')
