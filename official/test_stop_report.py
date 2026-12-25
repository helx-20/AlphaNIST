"""Check provenance, decision ordering and the metadata needed for the chronological split."""
from copy import deepcopy
from stop_report import CODE,TRIAL,SLOT,check


def reject(x):
    try:
        check(x,'formal','ab')
    except AssertionError:
        return
    raise AssertionError('bad trial accepted')


def run():
    z=dict(mode='formal',version=CODE,decision=TRIAL,actual=SLOT,source='new8',early=8,
           backward='highest',trial='ab',count=288,
           records=[dict(index=i,rank=j) for i in range(20100,20388) for j in range(2)])
    check(z,'formal','ab')
    for k in ('mode','version','decision','actual','source','early','backward','trial','count'):
        reject(dict(z,**{k:None}))
    other=deepcopy(z)
    other['records'][192],other['records'][191]=other['records'][191],other['records'][192]
    reject(other)
    v=dict(z,mode='pilot',trial=None,count=4,
           records=[dict(index=i,rank=j) for i in range(20910,20914) for j in range(2)])
    check(v,'pilot',None)
    print('Exact phase, source, law, chronological cut and precision binding OK')


if __name__=='__main__':
    run()
