"""Seed-pair identity, history offsets and classifier update cutoffs with no simulator I/O."""
from replica_release import identify, updates, CLASSIFIER


def reject(fun):
    try:
        fun()
    except AssertionError:
        return
    raise AssertionError('wrong seed or update schedule accepted')


def test():
    assert identify('flowplain',180,54036)==('SearchFlowplainS180U36','refresh','control')
    assert identify('histlight',144,59000)==('SearchHistlightS144U5000','history','tree')
    reject(lambda:identify('flowtree',66,59000))
    reject(lambda:identify('flatplain',142,54036))
    reject(lambda:identify('flatplain',180,57000))
    before=[f'FLOW_START {i} {CLASSIFIER} 64000 128000' for i in range(2)]
    changed=[f'FLOW_READY {i} 64000 {CLASSIFIER} {CLASSIFIER} 10000 0.04' for i in range(2)]
    assert not updates(before,'refresh','flowplain',142,5000,1999)
    assert len(updates(before+changed,'refresh','flowplain',142,5000,2000))==1
    reject(lambda:updates(before+changed,'refresh','flowplain',142,5000,4000))
    reject(lambda:updates(before+changed,'fixed','poolplain',142,5000,2000))
    times=[3200*j for j in range(1,11)]+[16000*j for j in range(3,10)]
    hist=[' '.join(map(str,['HISTORY_START',s,'histlight',28800,200,*times])) for s in (142,143)]
    hist.extend(f'HISTORY_READY {s} {t} {t*10+s} {CLASSIFIER} 0.01' for t in times for s in (142,143))
    assert len(updates(hist,'history','histlight',142,5000,5000))==17
    reject(lambda:updates(hist,'history','histlight',144,5000,5000))
    reject(lambda:updates(hist,'history','histlight',142,5000,4499))
    reject(lambda:updates(hist[:-1],'history','histlight',142,5000,5000))
    uniform=[f'HISTORY_START {s} flatplain 28800 0' for s in (146,147)]
    assert not updates(uniform,'history','flatplain',146,5000,5000)


if __name__=='__main__':
    test()
    print('replication release invariants passed')
