"""Verify both prior updates, shifted seeds and the two-event receipts."""
from copy import deepcopy
from pathlib import Path
import sys

from more_refresh_note import ARMS,previous,pilot_record,validate,check_against_train,read
from test_grow_refresh_note import reject


def test(m):
    root=Path(__file__).parent
    last=previous(root,m)
    pilot=read(root,f'Search{m.capitalize()}S68U60.json')
    subset=deepcopy(pilot['refresh'][:2])
    record=dict(refresh=subset,changes=pilot['changes'][:2])
    rng=[[a['offsets'][rank] for a in record['changes']] for rank in (0,1)]
    check_against_train(record,subset,rng,2)
    reject(lambda:check_against_train(record,subset,rng))
    bad=deepcopy(rng)
    bad[0][1]+=1
    reject(lambda:check_against_train(record,subset,bad,2))
    prior=last['fit']['current']
    for i,e in enumerate(subset,1):
        f=e['fit']
        tick=i*512
        f['previous']=prior
        reject(lambda:validate(e,prior,tick,True,320000))
        f['seed']=454731+320000+tick
        validate(e,prior,tick,True,320000)
        reject(lambda:validate(e,prior,tick,True))
        prior=f['current']


if __name__=='__main__':
    for m in ARMS:
        test(m)
    for m in sys.argv[1:]:
        folder=Path(__file__).parent
        pilot_record(folder,m,previous(folder,m))
    print('verified both prior updates, shifted seeds, pilot checks:',sys.argv[1:])
