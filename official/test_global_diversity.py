"""Tiny counterexamples for the terminal lineage tables."""
from copy import deepcopy
from global_diversity import check


def toy():
    return dict(paths=8,roots=6,safety=6,timeout=2,extra=2,slots=5,multiplicity=[5,0,1,0],
                by_path=[4,1,1,1,1],by_root=[2,1,1,1,1],by_slot=[1,1,1,1,1],
                by_safety=[2,1,1,1,1],root_ess=5.8,path_ess=6.7,loss_root_ess=5.6,
                loss_path_ess=6.3,per_10k={})


def reject(row,split=True):
    try:
        check(row,split)
    except AssertionError:
        return
    raise ValueError('invalid family summary passed')


if __name__=='__main__':
    data=toy()
    check(data,True)
    reject(data,False)
    for change in [
        dict(roots=5),dict(extra=1),dict(timeout=1),dict(slots=4),
        dict(multiplicity=[5,1,0,0]),dict(by_root=[1,2,1,1,1]),dict(by_safety=[1,2,1,1,1]),
        dict(root_ess=6.1),dict(loss_root_ess=5.9,loss_path_ess=5.8)
    ]:
        reject(dict(deepcopy(data),**change))
    flat=dict(data,paths=6,by_path=data['by_root'],timeout=0,extra=0,
              multiplicity=[6],path_ess=5.8,loss_path_ess=5.6)
    check(flat,False)
    reject(dict(flat,loss_path_ess=5.7),False)
    print('Failure lineage and weight summary tests passed.')
